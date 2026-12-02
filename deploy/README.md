# Public BeyondWords demo

You'll need a reachable Linux server with Docker Engine and Compose, plus a DNS hostname you control. Point the hostname's A record to the server's public IPv4 address. Add an AAAA record only if IPv6 is configured. Allow inbound TCP 80 and 443, and keep access on your SSH port. Caddy will provision and renew the HTTPS certificate. [Caddy automatic HTTPS](https://caddyserver.com/docs/automatic-https)

From the project workspace on your Mac, transfer the app and the trained model and cache:

```bash
rsync -av --progress \
  --exclude='.env' --exclude='.venv/' --exclude='.git/' \
  --exclude='data/' --exclude='dist/' --exclude='build/' --exclude='reports/' \
  beyondwords/ ubuntu@YOUR_SERVER:~/beyondwords/
```

On the server, substitute your actual hostname and start the stack:

```bash
cd ~/beyondwords
umask 077
[ -f .env ] || cp .env.example .env
export BEYONDWORDS_DOMAIN=demo.example.com
docker compose -f compose.yaml -f compose.public.yaml config --quiet
docker compose -f compose.yaml -f compose.public.yaml up -d --build
```

The public override removes the app's published port, disables AssemblyAI, and gives Caddy up to two simultaneous analysis requests. Visitors supply their transcript. Keep any local API key out of the server's `.env`. Public uploads go to your server for analysis, and the app does not retain them after processing.

From a separate network, visit `https://demo.example.com`. Upload a short speech recording, paste its transcript, and verify all three scores and the JSON export. Check health over HTTPS and confirm `ready: true` and `assemblyai_configured: false`:

```bash
curl -fsS https://demo.example.com/api/health
```

To stop the demo while keeping the stored TLS certificates, run the same Compose command with `down` in place of `up -d --build`.

## Hosted alternative with no server or custom domain

Hugging Face Docker Spaces can run the frontend, FastAPI, and CPU WavLM together. Create a public Docker Space on CPU Basic, or authenticate with a write-capable account and use the Hub API to create it. Hugging Face requires an eligible paid plan to create a CPU Basic Docker Space. CPU Basic has no additional hourly compute cost and can sleep after inactivity. [Space account requirements](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces) [Hugging Face Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)

Stage the upload from the project directory using `python deploy/package_space.py cache/space-public`. Choose a fresh output directory if it already exists. The staged folder includes the trained intensity weights. The Docker build downloads the pinned public encoder. The staging script copies an explicit file list and excludes local credentials, speech data and the local encoder cache. Upload the contents to the Space repository root, then wait for the build and verify the public URL with a short upload and manual transcript before sharing it.

## Front an existing HTTPS origin with CloudFront

Use a single website distribution and the origin's certificate hostname as the custom origin. Set the protocol to HTTPS only on port 443. For the default behavior, use **Redirect HTTP to HTTPS**, **AllViewerExceptHostHeader**, **CachingDisabled**, and the allowed-methods option that includes POST. Forwarding the viewer's Host can make CloudFront request a certificate for the CloudFront hostname from Caddy, which serves the origin certificate instead.

When the CloudFront hostname is assigned, configure the origin proxy to accept that exact browser Origin on `/api/analyze`. For the existing Caddy setup, add these lines inside the origin site's `handle /api/analyze` block, replacing both hostnames:

```caddyfile
@beyondwords_cdn header Origin https://your-distribution.cloudfront.net
request_header @beyondwords_cdn Origin https://your-origin.example.com
```

Keep the upload cap and upstream concurrency limit in that block. Validate and reload Caddy, then verify a browser upload and an exported result through the CloudFront URL. An unrelated browser Origin should continue to return HTTP 403 at the origin.

If AWS WAF blocks multipart speech uploads with its managed `SizeRestrictions_BODY` rule, verify the matching rule in WAF and set just that rule to Count for the demo. Leave the remaining WAF protections and Caddy request limits in place. The default managed rule blocks bodies over 8 KiB, which is too small for ordinary WAV uploads. [AWS WAF baseline rules](https://docs.aws.amazon.com/waf/latest/developerguide/aws-managed-rule-groups-baseline.html)
