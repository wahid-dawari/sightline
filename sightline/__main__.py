"""Command line: python -m sightline {run,find,serve}"""

import argparse
import sys

from .search import search


def main() -> None:
    parser = argparse.ArgumentParser(prog="sightline")
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="analyse a video")
    run_cmd.add_argument("video")
    run_cmd.add_argument("--config", help="JSON file with zones and watched spots")
    run_cmd.add_argument("--out", default="out")
    find = sub.add_parser("find", help="search a finished run by description")
    find.add_argument("out")
    find.add_argument("description")
    serve = sub.add_parser("serve", help="browse a finished run")
    serve.add_argument("out")
    serve.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()

    if args.command == "run":
        from .detect import Detector
        from .pipeline import Config, frames, run

        config = Config.load(args.config) if args.config else Config()
        try:
            result = run(frames(args.video, config.fps), Detector(), config)
        except ValueError as exc:
            sys.exit(str(exc))
        if result.background is None:
            sys.exit("the video has no readable frames")
        result.save(args.out)
        print(f"{len(result.tracks)} people, {len(result.events)} events saved to {args.out}")
    elif args.command == "find":
        found = search(args.out, args.description)
        if found["ignored"]:
            print("ignored:", ", ".join(found["ignored"]))
        for p in found["people"]:
            route = " > ".join(v["zone"] for v in p["route"]) or "-"
            print(f"{p['score']:.2f}  person {p['id']}  {p['start']}-{p['end']} s  route: {route}")
    else:
        import uvicorn

        from .web import create_app

        uvicorn.run(create_app(args.out), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
