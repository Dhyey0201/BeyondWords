"""Exercise a no-key, no-model app and a hosted offline preview in Chromium."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", default="http://127.0.0.1:8000")
    parser.add_argument("--preview", required=True)
    parser.add_argument("--upload", required=True, type=Path)
    parser.add_argument("--microphone-wav", required=True, type=Path)
    parser.add_argument("--channel", default="chromium")
    args = parser.parse_args()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=args.channel, args=["--use-fake-device-for-media-stream"]
        )
        context = browser.new_context(viewport={"width": 1440, "height": 1000})
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.app)
        expect(page.locator("#result-mode")).to_have_text("ILLUSTRATIVE / NO INFERENCE")
        expect(page.locator("#walkthrough-banner")).to_be_visible()
        page.locator("#connection-status").click()
        expect(page.locator("#setup-dialog")).to_be_visible()
        page.locator("#close-setup").click()

        page.locator("#record-button").click()
        expect(page.locator("#message")).to_contain_text("Microphone access was declined")

        # The injected capture source bypasses host-device permissions. Chromium
        # still records an actual MediaStream and decodes the resulting blob.
        page.evaluate("""(encoded) => {
            navigator.mediaDevices.getUserMedia = async () => {
                const context = new AudioContext();
                await context.resume();
                const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
                const source = context.createBufferSource();
                source.buffer = await context.decodeAudioData(bytes.buffer);
                source.loop = true;
                const destination = context.createMediaStreamDestination();
                source.connect(destination);
                source.start();
                return destination.stream;
            };
        }""", b64encode(args.microphone_wav.read_bytes()).decode("ascii"))
        page.locator("#record-button").click()
        expect(page.locator("#recording-status")).to_be_visible()
        expect(page.locator("#recording-time")).to_have_text("00:01")
        page.locator("#record-button").click()
        expect(page.locator("#recording-status")).to_be_hidden()
        expect(page.locator("#waveform-caption")).to_contain_text("Waveform from your recording")

        def upload():
            page.locator("#audio-file").set_input_files(args.upload)
            expect(page.locator("#waveform-caption")).to_contain_text("Waveform from your recording")
            expect(page.locator("#analyze-button")).to_be_enabled()

        upload()
        player = page.locator("#audio-player")
        expect(player).to_be_visible()
        player.evaluate("(audio) => audio.play()")
        page.wait_for_function("document.querySelector('#audio-player').currentTime > 0")
        page.locator("#analyze-button").click()
        expect(page.locator("#message")).to_contain_text("ASSEMBLYAI_API_KEY")

        def fail(route):
            request_body = route.request.post_data_buffer
            assert request_body and b"audio/wav" in request_body and b"RIFF" in request_body
            expect(page.locator("#analyze-button")).to_contain_text("Analyzing")
            route.fulfill(status=502, json={"detail": {"message": "Browser test provider failure"}})

        page.route("**/api/analyze", fail, times=1)
        page.locator("#analyze-button").click()
        expect(page.locator("#message")).to_contain_text("Browser test provider failure")
        page.locator("#transcript").fill("Zero.")
        with page.expect_response("**/api/analyze") as response:
            page.locator("#analyze-button").click()
        result = response.value.json()
        assert response.value.ok and result["transcript"]["source"] == "manual"
        assert all(prediction["probability"] is None for prediction in result["predictions"])
        expect(page.locator("#result-mode")).to_have_text("YOUR RECORDING / REAL REQUEST")
        expect(page.locator("#walkthrough-banner")).to_be_hidden()
        with page.expect_download() as download:
            page.locator("#export-button").click()
        assert json.loads(download.value.path().read_text()) == result

        page.locator("#reset-button").click()
        expect(player).to_be_hidden()
        expect(page.locator("#walkthrough-banner")).to_be_visible()
        for width in (1440, 390):
            page.set_viewport_size({"width": width, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            expect(page.locator("#record-button")).to_be_visible()
        assert not errors, errors

        preview = context.new_page()
        requests = []
        preview.on("request", lambda request: requests.append(request.url))
        preview.goto(args.preview)
        preview.locator("#audio-file").set_input_files(args.upload)
        expect(preview.locator("#waveform-caption")).to_contain_text("Waveform from your recording")
        preview.locator("#analyze-button").click()
        expect(preview.locator("#message")).to_contain_text("keeps selected audio in your browser")
        # No page-level HTTP requests should follow the document load.
        assert [url for url in requests if url.startswith(("http:", "https:"))] == [args.preview], requests
        assert not preview.evaluate("fetch('/api/health').then(() => true, () => false)")
        print(f"Chromium {browser.version}: browser checks passed", flush=True)


if __name__ == "__main__":
    main()
