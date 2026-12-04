"""Official MCP 1.x stdio, owned by one async task from enter to teardown."""
import asyncio
import concurrent.futures
import threading
from contextlib import AsyncExitStack


class MCPBridge:
    def __init__(self, config, startup_timeout=30):
        self.config = config or []
        self.startup_timeout = startup_timeout
        self.tools, self.sessions = [], {}
        self.thread = None

    async def _owner(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        self.done = asyncio.Event()
        try:
            async with AsyncExitStack() as stack:
                for server in self.config:
                    alias = server["name"]
                    params = StdioServerParameters(command=server["command"],
                        args=server.get("args", []), env=server.get("env"))
                    read, write = await stack.enter_async_context(stdio_client(params))
                    session = await stack.enter_async_context(ClientSession(read, write))
                    await session.initialize()
                    for tool in (await session.list_tools()).tools:
                        name = f"mcp_{alias}_{tool.name}"
                        self.tools.append({"name": name,
                            "description": tool.description or name, "schema": tool.inputSchema})
                        self.sessions[name] = (session, tool.name)
                self.ready.set_result(True)
                await self.done.wait()
        except BaseException as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            else:
                self.error = str(exc)

    def __enter__(self):
        if not self.config:
            return self
        self.ready = concurrent.futures.Future()
        self.loop = asyncio.new_event_loop()
        def run():
            asyncio.set_event_loop(self.loop)
            self.task = self.loop.create_task(self._owner())
            try:
                self.loop.run_until_complete(self.task)
            except asyncio.CancelledError:
                pass
            finally:
                self.loop.run_until_complete(self.loop.shutdown_asyncgens())
                self.loop.close()
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        try:
            self.ready.result(timeout=self.startup_timeout)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    async def _call(self, name, args):
        session, remote = self.sessions[name]
        result = await session.call_tool(remote, arguments=args)
        text = "\n".join(getattr(block, "text", "") for block in result.content)
        if result.isError:
            raise ValueError("MCP tool error: " + text)
        return text

    def call(self, name, args):
        future = asyncio.run_coroutine_threadsafe(self._call(name, args), self.loop)
        try:
            return future.result(timeout=30)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise ValueError("MCP tool timed out") from None

    def register(self, kernel):
        for tool in sorted(self.tools, key=lambda t: t["name"]):
            schema = tool["schema"]
            kernel.register(tool["name"], tool["description"], schema.get("properties", {}),
                            lambda name=tool["name"], **args: self.call(name, args),
                            owner="mcp", parameters=schema)
        kernel.on_unload("mcp", lambda: self.__exit__(None, None, None))

    def __exit__(self, *exc):
        if self.thread and self.thread.is_alive():
            if self.loop.is_running():
                if not self.ready.done():
                    # Initialization has not reached done.wait(); cancel its task.
                    self.loop.call_soon_threadsafe(self.task.cancel)
                elif hasattr(self, "done"):
                    self.loop.call_soon_threadsafe(self.done.set)
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError("MCP teardown did not finish")
