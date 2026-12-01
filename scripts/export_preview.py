"""Build an offline HTML preview. Live API calls are explicitly disabled."""
import argparse
from pathlib import Path


def export(project_root, destination):
    web = Path(project_root) / "web"
    document = (web / "index.html").read_text(encoding="utf-8")
    css = (web / "styles.css").read_text(encoding="utf-8")
    javascript = (web / "app.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
    policy = "connect-src 'none'; form-action 'none'; object-src 'none'; media-src blob:"
    document = document.replace('<meta charset="utf-8">', f'<meta charset="utf-8">\n  <meta http-equiv="Content-Security-Policy" content="{policy}">')
    document = document.replace('<link rel="stylesheet" href="styles.css">', f"<style>\n{css}\n</style>")
    document = document.replace('<script src="app.js" defer></script>', '')
    document = document.replace('</body>', f'<script>window.BEYONDWORDS_PREVIEW=true;</script>\n<script>\n{javascript}\n</script>\n</body>')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="BeyondWords_Preview.html")
    args = parser.parse_args()
    print(export(Path(__file__).resolve().parents[1], args.output))


if __name__ == "__main__":
    main()
