"""Render a CompetitorInsight into a PDF report using ReportLab."""

import io
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    ListFlowable,
    ListItem,
    PageBreak,
)

from app.models.schemas import CompetitorInsight


def _frequency_items(values: list[dict[str, Any]]) -> list[str]:
    """Format FrequencyValue/SingleValue items as readable strings."""
    out = []
    for item in values or []:
        value = item.get("value")
        freq = item.get("frequency")
        if value:
            out.append(f"{value} ({freq})" if freq else str(value))
    return out


def _tone_items(values: list[dict[str, Any]]) -> list[str]:
    out = []
    for item in values or []:
        tone = item.get("tone")
        intensity = item.get("intensity")
        if tone:
            out.append(f"{tone} — intensity {intensity}" if intensity else str(tone))
    return out


def _landing_page_rows(values: list[dict[str, Any]]) -> list[list[str]]:
    rows = []
    for lp in values or []:
        rows.append([
            str(lp.get("url", "")),
            str(lp.get("cta", "")),
            str(lp.get("incentive", "")),
            f"{lp.get('friction', '')} / {lp.get('personalization', '')}",
        ])
    return rows


def build_competitor_pdf(
    advertiser_name: str,
    platform: str,
    ad_count: int,
    ai_model: str | None,
    created_at: datetime | None,
    insights: CompetitorInsight,
) -> bytes:
    """Build a PDF report from validated competitor insights."""

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Heading1"],
        fontSize=22,
        leading=28,
        textColor=colors.HexColor("#1a1a2e"),
        spaceAfter=18,
    )
    heading2_style = ParagraphStyle(
        "Heading2Custom",
        parent=styles["Heading2"],
        fontSize=15,
        leading=20,
        textColor=colors.HexColor("#16213e"),
        spaceBefore=16,
        spaceAfter=8,
    )
    heading3_style = ParagraphStyle(
        "Heading3Custom",
        parent=styles["Heading3"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0f3460"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )
    small_style = ParagraphStyle(
        "SmallCustom",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
        textColor=colors.grey,
    )

    story: list[Any] = []

    # Title block
    story.append(Paragraph(f"Competitor Intelligence Report", title_style))
    story.append(Paragraph(f"<b>{advertiser_name}</b> · {platform.capitalize()}", heading2_style))

    meta_parts = []
    if ad_count:
        meta_parts.append(f"Ads analyzed: {ad_count}")
    if ai_model:
        meta_parts.append(f"AI model: {ai_model}")
    if created_at:
        if isinstance(created_at, datetime):
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            meta_parts.append(f"Generated: {created_at.strftime('%Y-%m-%d %H:%M UTC')}")
    story.append(Paragraph(" · ".join(meta_parts), small_style))
    story.append(Spacer(1, 0.25 * inch))

    data = insights.model_dump()
    segmentation = data.get("ad_segmentation", {}) or {}
    message_mapping = data.get("message_mapping", {}) or {}
    abm_signals = data.get("abm_signals", {}) or {}
    landing_pages = abm_signals.get("landing_pages", [])

    # ── Ad Segmentation ──
    story.append(Paragraph("Ad Segmentation", heading2_style))
    story.append(Paragraph(segmentation.get("summary", ""), body_style))
    story.append(Spacer(1, 0.1 * inch))

    seg_fields = [
        ("Offers", _frequency_items(segmentation.get("offers", []))),
        ("Personas", _frequency_items(segmentation.get("personas", []))),
        ("Locations", _frequency_items(segmentation.get("locations", []))),
        ("Industries", _frequency_items(segmentation.get("industries", []))),
        ("ABM Targets", _frequency_items(segmentation.get("abm_targets", []))),
        ("Pain Points & Key Messages", _frequency_items(segmentation.get("pain_points_and_key_messages", []))),
        ("Company Tiers", _frequency_items(segmentation.get("company_tiers", []))),
    ]
    for label, items in seg_fields:
        if items:
            story.append(Paragraph(f"<b>{label}</b>", heading3_style))
            story.append(ListFlowable([ListItem(Paragraph(it, body_style)) for it in items], bulletType="bullet"))

    story.append(PageBreak())

    # ── Message Mapping ──
    story.append(Paragraph("Message Mapping", heading2_style))
    msg_fields = [
        ("CTA Strategy", _frequency_items(message_mapping.get("cta_strategy", []))),
        ("Headline Patterns", _frequency_items(message_mapping.get("headline_patterns", []))),
        ("Tones & Emotions", _tone_items(message_mapping.get("tones_and_emotions", []))),
        ("Primary Value Props", _frequency_items(message_mapping.get("primary_value_props", []))),
        ("Secondary Value Props", _frequency_items(message_mapping.get("secondary_value_props", []))),
        ("Premium-tier Messaging", _frequency_items(message_mapping.get("premium_tier_messaging", []))),
    ]
    for label, items in msg_fields:
        if items:
            story.append(Paragraph(f"<b>{label}</b>", heading3_style))
            story.append(ListFlowable([ListItem(Paragraph(it, body_style)) for it in items], bulletType="bullet"))

    story.append(PageBreak())

    # ── ABM Signals ──
    story.append(Paragraph("ABM Signals", heading2_style))
    story.append(Paragraph(
        f"<b>Intent Score:</b> {abm_signals.get('intent_score', 'N/A')} · "
        f"<b>Named Accounts Count:</b> {abm_signals.get('named_accounts_count', 'N/A')}",
        body_style,
    ))
    story.append(Spacer(1, 0.1 * inch))

    abm_fields = [
        ("Patterns", _frequency_items(abm_signals.get("patterns", []))),
        ("Persona Density", [str(abm_signals.get("persona_density", ""))] if abm_signals.get("persona_density") else []),
        ("Offer Structures", _frequency_items(abm_signals.get("offer_structures", []))),
        ("Target Industries", _frequency_items(abm_signals.get("target_industries", []))),
        ("Account Tiers", _frequency_items(abm_signals.get("account_tiers", []))),
    ]
    for label, items in abm_fields:
        if items:
            story.append(Paragraph(f"<b>{label}</b>", heading3_style))
            story.append(ListFlowable([ListItem(Paragraph(it, body_style)) for it in items], bulletType="bullet"))

    # ── Landing Pages ──
    if landing_pages:
        story.append(Paragraph("Landing Pages", heading2_style))
        lp_rows = _landing_page_rows(landing_pages)
        table_data = [["URL", "CTA", "Incentive", "Friction / Personalization"]] + lp_rows
        table = Table(table_data, repeatRows=1, colWidths=[2.4 * inch, 1.0 * inch, 1.2 * inch, 1.4 * inch])
        table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f7")]),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(table)

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
