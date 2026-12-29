"""Command line interface.

  python -m mizaj predict "النص هنا"
  python -m mizaj predict --json "النص هنا"
  python -m mizaj serve --port 8000
  python -m mizaj train
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mizaj", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_predict = sub.add_parser("predict", help="predict sentiment of one text")
    p_predict.add_argument("text", help="Arabic text to classify")
    p_predict.add_argument("--json", action="store_true", help="output JSON")

    p_serve = sub.add_parser("serve", help="start the HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    sub.add_parser("train", help="download data, train, write metrics")

    args = parser.parse_args(argv)

    if args.command == "train":
        from .train import main as train_main

        train_main([])
        return 0
    if args.command == "serve":
        from .api import serve

        serve(host=args.host, port=args.port)
        return 0

    from .model import load_model, predict_text

    try:
        model = load_model()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    result = predict_text(model, args.text)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"{result['label']}  (probability {result['probability']:.1%})")
        for label, prob in sorted(result["probabilities"].items()):
            print(f"  {label}: {prob:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
