"""One-command helper to check or attach a live MedGemma 2 tunnel to the deployed Render app."""

import argparse
import os
import sys

import httpx

DEFAULT_RENDER_URL = "https://medical-rag-assistant-yhli.onrender.com"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check or register a live MedGemma 2 endpoint on Render.")
    parser.add_argument("tunnel_url", nargs="?", help="Cloudflare/Ollama base URL (e.g. https://...trycloudflare.com/v1)")
    parser.add_argument("--render-url", default=DEFAULT_RENDER_URL, help="Deployed Render app URL")
    parser.add_argument("--model", default="medgemma2:e4b", help="MedGemma model tag")
    parser.add_argument("--token", default=os.getenv("MEDGEMMA_ADMIN_TOKEN", ""), help="MEDGEMMA_ADMIN_TOKEN")
    args = parser.parse_args()

    render = args.render_url.rstrip("/")
    if args.tunnel_url:
        token = args.token.strip()
        if not token:
            print("Error: pass --token <MEDGEMMA_ADMIN_TOKEN> or set MEDGEMMA_ADMIN_TOKEN env var.", file=sys.stderr)
            return 1
        base = args.tunnel_url.strip().rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        resp = httpx.post(
            f"{render}/api/v1/clinical/medgemma-endpoint",
            headers={"x-admin-token": token},
            json={"base_url": base, "model_name": args.model},
            timeout=90.0,
        )
        resp.raise_for_status()
        print("Registered MedGemma 2:", resp.json())

    status = httpx.get(f"{render}/api/v1/clinical/agents-status", timeout=90.0)
    status.raise_for_status()
    print("Agents status:", status.json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
