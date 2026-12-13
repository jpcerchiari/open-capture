//! Look and feel, in the manner of a game console's system UI: heavy type over the picture,
//! button prompts for actions, line icons only where they help find something, one accent colour. Every colour and font comes from here.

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

/// Line icons, drawn rather than taken from a font so they share one stroke and look the same
/// on every system.
#[derive(Clone, Copy)]
pub enum Icon {
    /// No signal.
    Tv,
    /// No capture card, and the Source section.
    Gamepad,
    Hourglass,
    Speaker,
    Muted,
    Monitor,
    Camera,
    Info,
    Check,
    Warning,
}

/// Draws `icon` at `center`, `size` points across, on a 24-unit grid with a 2-unit stroke.
pub fn icon(painter: &Painter, center: Pos2, size: f32, icon: Icon, color: Color32) {
    let k = size / 24.0;
    let p = |x: f32, y: f32| center + vec2(x - 12.0, y - 12.0) * k;
    let stroke = Stroke::new(2.0 * k, color);
    let line = |points: &[(f32, f32)]| {
        let points: Vec<Pos2> = points.iter().map(|&(x, y)| p(x, y)).collect();
        // Round caps and joins, which egui's paths lack.
        for &q in &points {
            painter.circle_filled(q, k, color);
        }
        painter.add(egui::Shape::line(points, stroke));
    };
    let closed = |points: &[(f32, f32)]| {
        let mut points = points.to_vec();
        points.push(points[0]);
        line(&points);
    };
    let frame = |x0: f32, y0: f32, x1: f32, y1: f32, r: f32| {
        let rect = Rect::from_min_max(p(x0, y0), p(x1, y1));
        painter.rect_stroke(rect, r * k, stroke, egui::StrokeKind::Middle);
    };
    let ring = |x: f32, y: f32, r: f32| painter.circle_stroke(p(x, y), r * k, stroke);
    let dot = |x: f32, y: f32| painter.circle_filled(p(x, y), 1.4 * k, color);
    let arc = |r: f32| {
        let points: Vec<(f32, f32)> = (0..=8)
            .map(|i| {
                let a = (-45.0 + i as f32 * 11.25_f32).to_radians();
                (11.0 + r * a.cos(), 12.0 + r * a.sin())
            })
            .collect();
        line(&points);
    };
    let speaker = || {
        closed(&[
            (11.0, 5.0),
            (6.0, 9.0),
            (2.0, 9.0),
            (2.0, 15.0),
            (6.0, 15.0),
            (11.0, 19.0),
        ])
    };
    match icon {
        Icon::Tv => {
            frame(2.0, 7.0, 22.0, 20.0, 2.5);
            line(&[(7.0, 2.0), (12.0, 7.0), (17.0, 2.0)]);
        }
        Icon::Gamepad => {
            frame(2.0, 6.0, 22.0, 18.0, 5.0);
            line(&[(6.0, 12.0), (10.0, 12.0)]);
            line(&[(8.0, 10.0), (8.0, 14.0)]);
            dot(15.0, 11.0);
            dot(18.0, 13.0);
        }
        Icon::Hourglass => {
            line(&[(5.0, 2.0), (19.0, 2.0)]);
            line(&[(5.0, 22.0), (19.0, 22.0)]);
            line(&[
                (7.0, 2.0),
                (7.0, 6.0),
                (12.0, 12.0),
                (7.0, 18.0),
                (7.0, 22.0),
            ]);
            line(&[
                (17.0, 2.0),
                (17.0, 6.0),
                (12.0, 12.0),
                (17.0, 18.0),
                (17.0, 22.0),
            ]);
        }
        Icon::Speaker => {
            speaker();
            arc(5.0);
            arc(9.0);
        }
        Icon::Muted => {
            speaker();
            line(&[(16.0, 9.0), (22.0, 15.0)]);
            line(&[(22.0, 9.0), (16.0, 15.0)]);
        }
        Icon::Monitor => {
            frame(2.0, 3.0, 22.0, 17.0, 2.0);
            line(&[(8.0, 21.0), (16.0, 21.0)]);
            line(&[(12.0, 17.0), (12.0, 21.0)]);
        }
        Icon::Camera => {
            frame(2.0, 6.0, 22.0, 20.0, 2.0);
            line(&[(8.0, 6.0), (9.5, 3.0), (14.5, 3.0), (16.0, 6.0)]);
            ring(12.0, 13.0, 3.5);
        }
        Icon::Info => {
            ring(12.0, 12.0, 10.0);
            line(&[(12.0, 11.0), (12.0, 16.5)]);
            dot(12.0, 7.5);
        }
        Icon::Check => {
            ring(12.0, 12.0, 10.0);
            line(&[(8.0, 12.5), (11.0, 15.5), (16.5, 9.0)]);
        }
        Icon::Warning => {
            closed(&[(12.0, 3.0), (22.0, 20.0), (2.0, 20.0)]);
            line(&[(12.0, 9.0), (12.0, 13.5)]);
            dot(12.0, 16.5);
        }
    }
}
