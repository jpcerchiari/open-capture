//! Look and feel, in the manner of a game console's system UI: heavy type over the picture,
//! button prompts instead of icons, one accent colour. Every colour and font comes from here.

use std::sync::Arc;

use eframe::egui::{
    self, Align2, Color32, FontData, FontDefinitions, FontFamily, FontId, Painter, Pos2, Rect,
    Stroke, StrokeKind, vec2,
};

// Colours. Text is tinted cool, never pure white; the one hue is the app icon's pink.
pub const INK: Color32 = Color32::from_rgb(238, 238, 244);
pub const INK_DIM: Color32 = Color32::from_rgb(160, 162, 178);
pub const INK_FAINT: Color32 = Color32::from_rgb(104, 106, 122);
pub const ACCENT: Color32 = Color32::from_rgb(0xff, 0x3d, 0x6e);
pub const WARN: Color32 = Color32::from_rgb(255, 190, 80);
/// Behind the menu, over the dimmed picture.
pub const BACKDROP: Color32 = Color32::from_rgba_premultiplied(6, 6, 11, 222);
/// A raised surface: lighter, not shadowed.
pub const RAISED: Color32 = Color32::from_rgba_premultiplied(30, 30, 40, 238);
pub const HOVER: Color32 = Color32::from_rgba_premultiplied(16, 16, 16, 16);
pub const SCRIM: Color32 = Color32::from_rgba_premultiplied(0, 0, 0, 190);

// Type: Segoe UI Black for headings, Semibold for labels, Regular for text, on Windows.
pub fn display(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("display".into()))
}

pub fn strong(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("strong".into()))
}

pub fn body(size: f32) -> FontId {
    FontId::proportional(size)
}

/// A font file from the system's font folder; only Windows' are known for now.
fn system_font(file: &str) -> Option<Arc<FontData>> {
    // shortcut: macOS and Linux keep egui's default font; look up SF Pro / Inter there if it reads too thin.
    let dir = std::env::var_os("WINDIR")?;
    let bytes = std::fs::read(std::path::Path::new(&dir).join("Fonts").join(file)).ok()?;
    Some(Arc::new(FontData::from_owned(bytes)))
}

fn fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    for (name, file, family) in [
        ("segoe-ui", "segoeui.ttf", FontFamily::Proportional),
        (
            "segoe-ui-black",
            "seguibl.ttf",
            FontFamily::Name("display".into()),
        ),
        (
            "segoe-ui-semibold",
            "seguisb.ttf",
            FontFamily::Name("strong".into()),
        ),
    ] {
        let mut list = fallback.clone();
        if let Some(data) = system_font(file) {
            fonts.font_data.insert(name.into(), data);
            list.insert(0, name.into());
        }
        fonts.families.insert(family, list);
    }
    fonts
}

pub fn apply_theme(ctx: &egui::Context) {
    ctx.set_fonts(fonts());
    ctx.set_theme(egui::Theme::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        style.visuals.override_text_color = Some(INK);
        style.visuals.panel_fill = Color32::BLACK;
        style.visuals.hyperlink_color = ACCENT;
        style.visuals.selection.bg_fill = ACCENT;
    });
}

/// Fills `rect` with a gradient between `from` and `to`, top to bottom or left to right.
pub fn gradient(painter: &Painter, rect: Rect, from: Color32, to: Color32, horizontal: bool) {
    let mut mesh = egui::Mesh::default();
    let (b, c) = match horizontal {
        true => (to, from),
        false => (from, to),
    };
    mesh.colored_vertex(rect.left_top(), from);
    mesh.colored_vertex(rect.right_top(), b);
    mesh.colored_vertex(rect.left_bottom(), c);
    mesh.colored_vertex(rect.right_bottom(), to);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    painter.add(mesh);
}

/// A key prompt, like a console's button prompt: the key in a box, then what it does.
/// Returns its rect, for clicks.
pub fn prompt(painter: &Painter, at: Pos2, key: &str, action: &str, hovered: bool) -> Rect {
    let key_galley = painter.layout_no_wrap(key.to_owned(), strong(12.0), INK);
    let cap = Rect::from_min_size(at, vec2((key_galley.size().x + 12.0).max(24.0), 22.0));
    let action_galley = painter.layout_no_wrap(action.to_owned(), strong(15.0), INK);
    let whole = Rect::from_min_max(
        at,
        Pos2::new(cap.right() + 8.0 + action_galley.size().x, cap.bottom()),
    );
    if hovered {
        painter.rect_filled(whole.expand2(vec2(8.0, 6.0)), 6, HOVER);
    }
    painter.rect_stroke(cap, 4, Stroke::new(1.5, INK), StrokeKind::Inside);
    painter.galley(cap.center() - key_galley.size() / 2.0, key_galley, INK);
    let y = cap.center().y - action_galley.size().y / 2.0;
    painter.galley(Pos2::new(cap.right() + 8.0, y), action_galley, INK);
    whole
}

/// Width `prompt` takes for these labels.
pub fn prompt_width(painter: &Painter, key: &str, action: &str) -> f32 {
    let key = painter
        .layout_no_wrap(key.to_owned(), strong(12.0), INK)
        .size()
        .x;
    let action = painter
        .layout_no_wrap(action.to_owned(), strong(15.0), INK)
        .size()
        .x;
    (key + 12.0).max(24.0) + 8.0 + action
}

/// A small triangle pointing left or right, the menu's value arrows.
pub fn arrow(painter: &Painter, center: Pos2, right: bool, color: Color32) {
    let w = if right { 5.0 } else { -5.0 };
    let points = vec![
        center + vec2(-w, -6.0),
        center + vec2(w, 0.0),
        center + vec2(-w, 6.0),
    ];
    painter.add(egui::Shape::convex_polygon(points, color, Stroke::NONE));
}

/// Text at `pos`, anchored by `align`; returns where it went.
pub fn text(
    painter: &Painter,
    pos: Pos2,
    align: Align2,
    text: &str,
    font: FontId,
    color: Color32,
) -> Rect {
    painter.text(pos, align, text, font, color)
}
