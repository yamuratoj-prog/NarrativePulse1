"""Графики ритма/напряжения и экспорт отчётов (HTML / Markdown / JSON)."""
from __future__ import annotations

import base64
import html
import io
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.domain.entities import ISSUE_TITLES  # noqa: E402
from app.services.analyzer_service import serialize_document  # noqa: E402
from app.storage.models import DocumentORM  # noqa: E402


def render_chart_base64(doc: dict[str, Any]) -> str:
    a = doc["analysis"] or {}
    tension, rhythm, coh = a.get("tension", []), a.get("rhythm", []), a.get("cohesion", [])
    x = list(range(1, len(tension) + 1))
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)
    ax = axes[0]
    ax.plot(x, tension, color="#d9480f", marker="o", lw=2)
    ax.fill_between(x, tension, alpha=0.15, color="#d9480f")
    for it in doc["issues"]:
        if it["status"] == "open":
            ax.axvline(it["segment_index"] + 1, color="#868e96", alpha=0.25, lw=3)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Напряжение")
    ax.set_title("Кривая напряжения, ритм и связность по сценам")
    axes[1].bar(x, rhythm, color="#1c7ed6")
    axes[1].set_ylabel("Ср. длина\nпредложения")
    axes[2].plot(x, coh, color="#2b8a3e", marker="s")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Связность\nс предыдущей")
    axes[2].set_xlabel("Сцена / сегмент")
    for axx in axes:
        axx.grid(alpha=0.25)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class ReportService:
    def to_json(self, doc: DocumentORM) -> str:
        return json.dumps(serialize_document(doc), ensure_ascii=False, indent=2)

    def to_markdown(self, doc: DocumentORM) -> str:
        d = serialize_document(doc, with_text=False)
        st = (d["analysis"] or {}).get("stats", {})
        lines = [f"# Отчёт NarrativePulse: {d['title']}", "",
                 f"Сегментов: **{st.get('segments')}**, слов: **{st.get('words')}**, "
                 f"среднее напряжение: **{st.get('mean_tension')}**, MATTR: **{st.get('mattr')}**", "",
                 "## Кривая напряжения", "", "| Сегмент | Напряжение | Ср. длина предл. | Связность |", "|---|---|---|---|"]
        a = d["analysis"] or {}
        for i, s in enumerate(d["segments"]):
            lines.append(f"| {s['title']} | {a['tension'][i]} | {a['rhythm'][i]} | {a['cohesion'][i]} |")
        lines += ["", "## Замечания (по персонализированному приоритету)", ""]
        for it in d["issues"]:
            seg = d["segments"][it["segment_index"]]["title"]
            lines += [f"### {ISSUE_TITLES.get(it['type'], it['type'])} - {seg} [{it['status']}]",
                      f"- приоритет: {it['priority']}, p(принятия): {it['p_accept']}, триггер: {it['trigger']}",
                      f"- {it['message']}", f"- Рекомендация: {it['suggestion']}", ""]
        if not d["issues"]:
            lines.append("Замечаний не найдено.")
        return "\n".join(lines)

    def to_html(self, doc: DocumentORM) -> str:
        d = serialize_document(doc, with_text=False)
        img = render_chart_base64(d)
        st = (d["analysis"] or {}).get("stats", {})
        cards = "".join(
            f"<div class='c'><b>{html.escape(ISSUE_TITLES.get(i['type'], i['type']))}</b> · "
            f"{html.escape(d['segments'][i['segment_index']]['title'])} <i>[{i['status']}]</i>"
            f"<div class='m'>приоритет {i['priority']} · p(принятия) {i['p_accept']}</div>"
            f"<p>{html.escape(i['message'])}</p><p><b>Рекомендация:</b> {html.escape(i['suggestion'])}</p></div>"
            for i in d["issues"]) or "<p>Замечаний не найдено.</p>"
        stats = " · ".join(f"{k}: <b>{v}</b>" for k, v in st.items())
        return (
            "<!doctype html><html lang='ru'><head><meta charset='utf-8'>"
            f"<title>NarrativePulse - {html.escape(d['title'])}</title><style>"
            "body{font-family:system-ui,sans-serif;max-width:920px;margin:2rem auto;padding:0 1rem;color:#212529}"
            ".c{border:1px solid #dee2e6;border-radius:10px;padding:.8rem 1rem;margin:.7rem 0}"
            ".m{color:#868e96;font-size:.85rem}img{max-width:100%}</style></head><body>"
            f"<h1>{html.escape(d['title'])}</h1><p>{stats}</p>"
            f"<img alt='График' src='data:image/png;base64,{img}'><h2>Замечания</h2>{cards}</body></html>"
        )
