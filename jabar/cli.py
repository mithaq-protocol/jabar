"""JABAR CLI: python -m jabar.cli <command>"""
import argparse, json, sys
from .registry import load_registry
from .router import route
from .backends import execute, health

def main(argv=None):
    p = argparse.ArgumentParser(prog="jabar", description="JABAR — one brain, thirty specialists")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("components")
    sub.add_parser("health")
    a = sub.add_parser("ask"); a.add_argument("prompt")
    r = sub.add_parser("route"); r.add_argument("prompt")
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8090)
    args = p.parse_args(argv)
    reg = load_registry()
    if args.cmd == "components":
        for c in reg["components"]:
            print(f"{c['id']:14} {c['category']:12} {c['license_flag']:14} {c['name']}")
    elif args.cmd == "health":
        for c in reg["components"]:
            if c["endpoint"] != "-":
                print(f"{c['id']:14} {'LIVE' if health(c['endpoint']) else 'down'}  {c['endpoint']}")
    elif args.cmd == "route":
        print(json.dumps(route(args.prompt), ensure_ascii=False, indent=2))
    elif args.cmd == "ask":
        plan = route(args.prompt)
        print(json.dumps(execute(reg, plan, args.prompt), ensure_ascii=False, indent=2))
    elif args.cmd == "serve":
        from .gateway import serve
        serve(port=args.port)
    return 0

if __name__ == "__main__":
    sys.exit(main())
