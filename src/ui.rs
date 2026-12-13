//! Look and feel: the theme and the few custom widgets the player controls use.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Rect, Response, Sense, Stroke, Ui, vec2,
};

/// The app icon's gradient, pink to orange.
pub const ACCENT: Color32 = Color32::from_rgb(0xff, 0x3d, 0x6e);
pub const ACCENT_2: Color32 = Color32::from_rgb(0xff, 0x8a, 0x4c);
/// Floating surfaces over the video.
pub const SURFACE: Color32 = Color32::from_rgba_premultiplied(17, 18, 30, 236);
pub const SURFACE_RAISED: Color32 = Color32::from_rgb(34, 36, 56);
pub const TEXT: Color32 = Color32::from_rgb(232, 233, 240);
pub const TEXT_DIM: Color32 = Color32::from_rgb(150, 153, 172);
pub const OK: Color32 = Color32::from_rgb(72, 214, 140);
pub const WARN: Color32 = Color32::from_rgb(255, 196, 82);
pub const BAD: Color32 = Color32::from_rgb(255, 92, 92);

pub fn apply_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        let v = &mut style.visuals;
        v.override_text_color = Some(TEXT);
        v.panel_fill = Color32::BLACK;
        v.window_fill = SURFACE;
        v.extreme_bg_color = Color32::from_rgb(12, 13, 22);
        v.selection.bg_fill = ACCENT.gamma_multiply(0.85);
        v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
        v.hyperlink_color = ACCENT_2;
        v.window_corner_radius = CornerRadius::same(14);
        v.menu_corner_radius = CornerRadius::same(10);
        v.popup_shadow = egui::Shadow {
            offset: [0, 6],
            blur: 18,
            spread: 0,
            color: Color32::from_black_alpha(140),
        };
        for (w, fill) in [
            (&mut v.widgets.noninteractive, SURFACE_RAISED),
            (&mut v.widgets.inactive, SURFACE_RAISED),
            (&mut v.widgets.hovered, Color32::from_rgb(48, 50, 76)),
            (&mut v.widgets.active, Color32::from_rgb(60, 62, 92)),
            (&mut v.widgets.open, Color32::from_rgb(48, 50, 76)),
        ] {
            w.bg_fill = fill;
            w.weak_bg_fill = fill;
            w.corner_radius = CornerRadius::same(8);
            w.bg_stroke = Stroke::NONE;
        }
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_DIM);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_white_alpha(14));
        style.spacing.item_spacing = vec2(8.0, 8.0);
        style.spacing.button_padding = vec2(10.0, 6.0);
        style.spacing.interact_size.y = 30.0;
        style.spacing.slider_rail_height = 6.0;
        for (text_style, size) in [
            (egui::TextStyle::Body, 15.0),
            (egui::TextStyle::Button, 15.0),
            (egui::TextStyle::Small, 12.0),
            (egui::TextStyle::Heading, 20.0),
        ] {
            if let Some(font) = style.text_styles.get_mut(&text_style) {
                font.size = size;
            }
        }
    });
}

/// Fills `rect` with a vertical gradient from `top` to `bottom`.
pub fn vertical_gradient(painter: &egui::Painter, rect: Rect, top: Color32, bottom: Color32) {
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), top);
    mesh.colored_vertex(rect.right_top(), top);
    mesh.colored_vertex(rect.left_bottom(), bottom);
    mesh.colored_vertex(rect.right_bottom(), bottom);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    painter.add(mesh);
}

/// A floating rounded surface over the video.
pub fn surface() -> egui::Frame {
    egui::Frame::new()
        .fill(SURFACE)
        .corner_radius(CornerRadius::same(16))
        .stroke(Stroke::new(1.0, Color32::from_white_alpha(18)))
        .inner_margin(egui::Margin::same(10))
        .shadow(egui::Shadow {
            offset: [0, 8],
            blur: 24,
            spread: 0,
            color: Color32::from_black_alpha(120),
        })
}

/// A round icon button; `active` gives it the accent fill.
pub fn icon_button(ui: &mut Ui, icon: &str, active: bool) -> Response {
    let size = vec2(40.0, 40.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let t = ui
            .ctx()
            .animate_bool_with_time(response.id, response.hovered(), 0.12);
        if active {
            painter.circle_filled(rect.center(), 20.0, ACCENT);
        } else {
            painter.circle_filled(
                rect.center(),
                20.0,
                Color32::from_white_alpha((t * 28.0) as u8),
            );
        }
        let color = if ui.is_enabled() {
            Color32::WHITE
        } else {
            TEXT_DIM
        };
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            icon,
            FontId::proportional(19.0),
            color,
        );
    }
    response
}

/// An on/off switch.
pub fn toggle(ui: &mut Ui, on: &mut bool) -> Response {
    let size = vec2(42.0, 24.0);
    let (rect, mut response) = ui.allocate_exact_size(size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let t = ui.ctx().animate_bool_with_time(response.id, *on, 0.15);
        let painter = ui.painter();
        let radius = rect.height() / 2.0;
        painter.rect_filled(rect, radius, SURFACE_RAISED.lerp_to_gamma(ACCENT, t));
        let x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), t);
        painter.circle_filled(egui::pos2(x, rect.center().y), radius - 3.0, Color32::WHITE);
    }
    response
}

/// A row of mutually exclusive options; `None` in `enabled` greys one out with that hint.
/// Returns the option clicked, if any.
pub fn segmented<T: PartialEq + Copy>(
    ui: &mut Ui,
    current: T,
    options: &[(T, String, Option<&str>)],
) -> Option<T> {
    let mut picked = None;
    let width = ui.available_width();
    let gap = 4.0;
    let each = ((width - gap * (options.len() as f32 - 1.0)) / options.len() as f32).max(36.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (value, label, disabled) in options {
            let selected = *value == current;
            let (rect, response) = ui.allocate_exact_size(vec2(each, 30.0), Sense::click());
            let enabled = disabled.is_none();
            let response = match disabled {
                Some(hint) => response.on_hover_text(*hint),
                None => response,
            };
            if ui.is_rect_visible(rect) {
                let painter = ui.painter();
                if selected {
                    painter.rect_filled(rect, 8, ACCENT);
                } else {
                    let fill = if response.hovered() && enabled {
                        Color32::from_rgb(48, 50, 76)
                    } else {
                        SURFACE_RAISED
                    };
                    painter.rect_filled(rect, 8, fill);
                }
                let color = match (selected, enabled) {
                    (true, _) => Color32::WHITE,
                    (false, true) => TEXT,
                    (false, false) => TEXT_DIM.gamma_multiply(0.6),
                };
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::proportional(14.0),
                    color,
                );
            }
            if enabled && response.clicked() && !selected {
                picked = Some(*value);
            }
        }
    });
    picked
}

/// A titled group in the settings panel.
pub fn section(ui: &mut Ui, icon: &str, title: &str, add_contents: impl FnOnce(&mut Ui)) {
    egui::Frame::new()
        .fill(Color32::from_white_alpha(6))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(egui::Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(icon).size(16.0).color(ACCENT_2));
                ui.label(egui::RichText::new(title).size(15.0).strong());
            });
            ui.add_space(2.0);
            add_contents(ui);
        });
}

/// A label above a control, dimmed.
pub fn caption(ui: &mut Ui, text: &str) {
    ui.label(egui::RichText::new(text).size(12.5).color(TEXT_DIM));
}

/// A setting with a switch on the right and an explanation below.
pub fn switch_row(ui: &mut Ui, title: &str, hint: &str, on: &mut bool) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(title);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            changed = toggle(ui, on).changed();
        });
    });
    caption(ui, hint);
    changed
}

/// A small rounded tag, like "FSR" or "120 fps".
pub fn chip(ui: &mut Ui, text: &str, color: Color32) -> Response {
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), FontId::proportional(12.5), color);
    let size = galley.size() + vec2(14.0, 6.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter()
        .rect_filled(rect, rect.height() / 2.0, color.gamma_multiply(0.16));
    ui.painter()
        .galley(rect.center() - galley.size() / 2.0, galley, color);
    response
}

/// A coloured dot, for status.
pub fn dot(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.5, color);
}
