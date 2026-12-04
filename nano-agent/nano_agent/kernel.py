"""A deliberately small registry with visible middleware and unload ownership."""
import json
from functools import partial


class Kernel:
    def __init__(self):
        self.tools = {}
        self.middleware = []
        self.cleanups = {}
        self.plugins = set()

    def install(self, name, setup):
        """setup(kernel) registers owner=name resources and returns optional cleanup.

        Failed setup cannot leave a half-installed registry behind. The plugin
        must register its cleanup as soon as it acquires an external resource.
        """
        if name in self.plugins:
            raise ValueError(f"plugin already installed: {name}")
        try:
            cleanup = setup(self)
            if cleanup is not None:
                self.on_unload(name, cleanup)
            self.plugins.add(name)
        except BaseException:
            self.unload(name)
            raise

    def register(
        self, name, description, properties, handler,
        owner="core", required=None, parameters=None,
    ):
        if name in self.tools:
            raise ValueError(f"duplicate tool: {name}")
        if parameters is None:
            parameters = {
                "type": "object",
                "properties": properties,
                "required": required or [],
                "additionalProperties": False,
            }
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        self.tools[name] = (schema, handler, owner)

    def use(self, owner, middleware):
        self.middleware.append((owner, middleware))

    def on_unload(self, owner, callback):
        self.cleanups.setdefault(owner, []).append(callback)

    def unload(self, owner):
        self.plugins.discard(owner)
        for cleanup in reversed(self.cleanups.pop(owner, [])):
            cleanup()
        self.tools = {k: v for k, v in self.tools.items() if v[2] != owner}
        self.middleware = [(o, m) for o, m in self.middleware if o != owner]

    def close(self):
        for owner in set(self.cleanups) | self.plugins:
            self.unload(owner)

    def schemas(self):
        return json.loads(json.dumps([self.tools[n][0] for n in sorted(self.tools)], sort_keys=True))

    def execute(self, name, args):
        if name not in self.tools or not isinstance(args, dict):
            raise ValueError(f"unknown tool or invalid arguments: {name}")
        def dispatch(tool, values):
            schema, handler, _ = self.tools[tool]
            params = schema["function"]["parameters"]
            properties = params.get("properties", {})
            if params.get("additionalProperties") is False and set(values) - set(properties):
                raise ValueError("unexpected tool argument")
            if set(params.get("required", [])) - set(values):
                raise ValueError("missing required tool argument")
            for key, value in values.items():
                expected = properties.get(key, {}).get("type")
                if expected == "string" and not isinstance(value, str):
                    raise ValueError(f"{key} must be a string")
                if expected == "integer" and (not isinstance(value,
                    int) or isinstance(value, bool)):
                    raise ValueError(f"{key} must be an integer")
            return handler(**values)
        chain = dispatch
        for _, middleware in reversed(self.middleware):
            chain = partial(middleware, nxt=chain)
        return chain(name, args)
