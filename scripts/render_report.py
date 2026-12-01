"""Render a shareable HTML report from real evaluation.json, without chart dependencies."""
import argparse
import html
import json
from pathlib import Path

COLORS = {"text": "#747b88", "audio": "#2959df", "combined": "#539b25"}
NAMES = {"text": "Transcript", "audio": "WavLM audio", "combined": "Combined"}


def number(value, digits=3):
    return "—" if value is None else f"{float(value):.{digits}f}"


def render(source, destination):
    report = json.loads(Path(source).read_text(encoding="utf-8"))
    if report.get("evaluation_split") != "test" or not report.get("models"):
        raise ValueError("Expected a genuine evaluation report with test models")
    escape = html.escape
    rows, paths, legends = [], [], []
    for name, metrics in report["models"].items():
        color = COLORS.get(name, "#333333")
        label = NAMES.get(name, name)
        rows.append("<tr>" + f"<th>{escape(label)}</th>" + "".join(
            f"<td>{number(metrics.get(key))}</td>" for key in ["macro_f1", "balanced_accuracy", "auroc", "soft_target_brier", "soft_target_ece"]
        ) + f"<td>{number(metrics.get('abstention', {}).get('coverage'))}</td></tr>")
        points = []
        for b in metrics.get("reliability_bins", []):
            if b["count"] and b.get("mean_probability") is not None:
                x, y = 60 + 340 * b["mean_probability"], 400 - 340 * b["listener_positive_fraction"]
                points.append(f"{x:.2f},{y:.2f}")
                paths.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}"><title>{escape(label)}: n={int(b["count"])}</title></circle>')
        if points:
            paths.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
        legends.append(f'<span style="border-left:4px solid {color};padding-left:8px">{escape(label)}</span>')
    bootstrap = escape(json.dumps(report.get("bootstrap", {}), indent=2))
    metadata = report.get("model_metadata", {})
    content = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BeyondWords evaluation</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;color:#19201d;background:#f7f8f2;margin:0}}main{{max-width:1100px;margin:auto;padding:48px 24px}}h1{{font-size:48px;letter-spacing:-2px;margin:8px 0}}.eyebrow{{letter-spacing:2px;font-size:12px;color:#2959df}}.card{{background:white;border:1px solid #dde0d7;border-radius:12px;padding:24px;margin:24px 0}}table{{width:100%;border-collapse:collapse}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #e7e9e3}}.scroll{{overflow-x:auto}}svg{{width:100%;max-width:480px;height:auto}}.legend{{display:flex;gap:24px;flex-wrap:wrap}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}small{{color:#616b61}}</style>
<main><p class="eyebrow">BEYONDWORDS / HELD-OUT EVALUATION</p><h1>What did the experiment show?</h1>
<p>{int(report.get('test_clips', 0))} test clips · {int(report.get('test_speakers', 0))} test speakers · probabilities fitted using separate validation data.</p>
<p><small>Task: listener-perceived frustration. This report was rendered from the supplied evaluation file; it does not establish broad deployment readiness.</small></p>
<section class="card scroll"><h2>Model comparison</h2><table><thead><tr><th>Model</th><th>Macro F1 ↑</th><th>Balanced acc. ↑</th><th>AUROC ↑</th><th>Soft Brier ↓</th><th>Soft ECE ↓</th><th>Coverage</th></tr></thead><tbody>{''.join(rows)}</tbody></table><p><small>Soft Brier is squared error against listener vote fractions. Coverage uses the configured review band; choose that band before inspecting test results.</small></p></section>
<section class="card"><h2>Do probabilities match listener judgments?</h2><div class="legend">{''.join(legends)}</div>
<svg viewBox="0 0 470 460" role="img" aria-label="Reliability plot comparing mean predicted probability and listener positive fraction"><path d="M60 60V400H400" fill="none" stroke="#aaa"/><path d="M60 400L400 60" stroke="#bcc3b9" stroke-dasharray="5 5"/>{''.join(paths)}<text x="60" y="420">0</text><text x="390" y="420">1</text><text x="40" y="70">1</text><text x="110" y="450">Mean predicted probability</text><text transform="translate(18 330) rotate(-90)">Listener positive fraction</text></svg></section>
<section class="card"><h2>Speaker bootstrap intervals</h2><p>Models share resampled speakers for paired comparisons. Interpret small-speaker studies cautiously.</p><pre>{bootstrap}</pre></section>
<section class="card"><h2>Reproducibility</h2><p>Training manifest fingerprint: <code>{escape(str(metadata.get('manifest_sha256', 'unavailable')))}</code></p><p>Encoder: {escape(str(metadata.get('audio_model_id', 'text only')))}</p><details><summary>Notes and split information</summary><pre>{escape(json.dumps({'notes': report.get('notes'), 'splits': report.get('split_report'), 'warnings': metadata.get('warnings', [])}, indent=2))}</pre></details></section></main></html>'''
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--output", default="reports/index.html")
    args = parser.parse_args()
    print(render(args.report, args.output))


if __name__ == "__main__":
    main()
