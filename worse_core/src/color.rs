//! Color components use straight alpha, with `0.0` fully transparent and `1.0` opaque.
//! Hue is in degrees. HSL and HSV use gamma-encoded sRGB and `[0, 1]` for their
//! other color components. XYZ uses the D65 white point with reference white `Y = 1`.
//! Conversions that derive a hue return it in `[0, 360)`, using zero when chroma is zero.

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Color {
    Srgba(Srgba),
    LinearRgba(LinearRgba),
    Hsla(Hsla),
    Hsva(Hsva),
    Oklaba(Oklaba),
    Oklcha(Oklcha),
    Xyza(Xyza),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Srgba {
    pub red: f32,
    pub green: f32,
    pub blue: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearRgba {
    pub red: f32,
    pub green: f32,
    pub blue: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hsla {
    pub hue: f32,
    pub saturation: f32,
    pub lightness: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hsva {
    pub hue: f32,
    pub saturation: f32,
    pub value: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oklaba {
    pub lightness: f32,
    pub a: f32,
    pub b: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oklcha {
    pub lightness: f32,
    pub chroma: f32,
    pub hue: f32,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xyza {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    /// The alpha channel.
    pub w: f32,
}

impl Color {
    pub const BLACK: Self = Self::Srgba(Srgba::BLACK);
    pub const WHITE: Self = Self::Srgba(Srgba::WHITE);
    pub const TRANSPARENT: Self = Self::Srgba(Srgba::TRANSPARENT);

    pub const fn srgb(red: f32, green: f32, blue: f32) -> Self {
        Self::Srgba(Srgba::rgb(red, green, blue))
    }

    pub const fn srgba(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self::Srgba(Srgba::new(red, green, blue, alpha))
    }

    pub const fn linear_rgb(red: f32, green: f32, blue: f32) -> Self {
        Self::LinearRgba(LinearRgba::rgb(red, green, blue))
    }

    pub const fn linear_rgba(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self::LinearRgba(LinearRgba::new(red, green, blue, alpha))
    }

    pub const fn hsla(hue: f32, saturation: f32, lightness: f32, alpha: f32) -> Self {
        Self::Hsla(Hsla::new(hue, saturation, lightness, alpha))
    }

    pub const fn hsva(hue: f32, saturation: f32, value: f32, alpha: f32) -> Self {
        Self::Hsva(Hsva::new(hue, saturation, value, alpha))
    }

    pub const fn oklaba(lightness: f32, a: f32, b: f32, alpha: f32) -> Self {
        Self::Oklaba(Oklaba::new(lightness, a, b, alpha))
    }

    pub const fn oklcha(lightness: f32, chroma: f32, hue: f32, alpha: f32) -> Self {
        Self::Oklcha(Oklcha::new(lightness, chroma, hue, alpha))
    }

    pub const fn xyza(x: f32, y: f32, z: f32, alpha: f32) -> Self {
        Self::Xyza(Xyza::new(x, y, z, alpha))
    }

    pub const fn alpha(self) -> f32 {
        match self {
            Self::Srgba(color) => color.alpha,
            Self::LinearRgba(color) => color.alpha,
            Self::Hsla(color) => color.alpha,
            Self::Hsva(color) => color.alpha,
            Self::Oklaba(color) => color.alpha,
            Self::Oklcha(color) => color.alpha,
            Self::Xyza(color) => color.w,
        }
    }

    pub const fn with_alpha(self, alpha: f32) -> Self {
        match self {
            Self::Srgba(color) => Self::Srgba(Srgba { alpha, ..color }),
            Self::LinearRgba(color) => Self::LinearRgba(LinearRgba { alpha, ..color }),
            Self::Hsla(color) => Self::Hsla(Hsla { alpha, ..color }),
            Self::Hsva(color) => Self::Hsva(Hsva { alpha, ..color }),
            Self::Oklaba(color) => Self::Oklaba(Oklaba { alpha, ..color }),
            Self::Oklcha(color) => Self::Oklcha(Oklcha { alpha, ..color }),
            Self::Xyza(color) => Self::Xyza(Xyza { w: alpha, ..color }),
        }
    }

    pub fn to_srgba(self) -> Srgba {
        match self {
            Self::Srgba(color) => color,
            Self::Hsla(color) => color.into(),
            Self::Hsva(color) => color.into(),
            _ => self.to_linear_rgba().into(),
        }
    }

    pub fn to_linear_rgba(self) -> LinearRgba {
        match self {
            Self::LinearRgba(color) => color,
            Self::Srgba(color) => color.into(),
            Self::Hsla(color) => color.into(),
            Self::Hsva(color) => color.into(),
            Self::Oklaba(color) => color.into(),
            Self::Oklcha(color) => color.into(),
            Self::Xyza(color) => color.into(),
        }
    }

    /// Converts to HSL after clipping sRGB channels to `[0, 1]`.
    pub fn to_hsla(self) -> Hsla {
        match self {
            Self::Hsla(color) => color,
            _ => self.to_srgba().into(),
        }
    }

    /// Converts to HSV after clipping sRGB channels to `[0, 1]`.
    pub fn to_hsva(self) -> Hsva {
        match self {
            Self::Hsva(color) => color,
            _ => self.to_srgba().into(),
        }
    }

    pub fn to_oklaba(self) -> Oklaba {
        match self {
            Self::Oklaba(color) => color,
            Self::Oklcha(color) => color.into(),
            _ => self.to_linear_rgba().into(),
        }
    }

    pub fn to_oklcha(self) -> Oklcha {
        match self {
            Self::Oklcha(color) => color,
            _ => self.to_oklaba().into(),
        }
    }

    pub fn to_xyza(self) -> Xyza {
        match self {
            Self::Xyza(color) => color,
            _ => self.to_linear_rgba().into(),
        }
    }
}

impl Srgba {
    pub const BLACK: Self = Self::rgb(0.0, 0.0, 0.0);
    pub const WHITE: Self = Self::rgb(1.0, 1.0, 1.0);
    pub const TRANSPARENT: Self = Self::new(0.0, 0.0, 0.0, 0.0);

    pub const fn new(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self {
            red,
            green,
            blue,
            alpha,
        }
    }

    pub const fn rgb(red: f32, green: f32, blue: f32) -> Self {
        Self::new(red, green, blue, 1.0)
    }

    pub const fn from_rgb8(red: u8, green: u8, blue: u8) -> Self {
        Self::from_rgba8(red, green, blue, u8::MAX)
    }

    pub const fn from_rgba8(red: u8, green: u8, blue: u8, alpha: u8) -> Self {
        Self::new(
            red as f32 / 255.0,
            green as f32 / 255.0,
            blue as f32 / 255.0,
            alpha as f32 / 255.0,
        )
    }

    pub const fn to_array(self) -> [f32; 4] {
        [self.red, self.green, self.blue, self.alpha]
    }

    /// Clips channels to `[0, 1]`, then rounds to the nearest byte in RGBA order.
    pub fn to_rgba8(self) -> [u8; 4] {
        self.to_array()
            .map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8)
    }
}

impl LinearRgba {
    pub const BLACK: Self = Self::rgb(0.0, 0.0, 0.0);
    pub const WHITE: Self = Self::rgb(1.0, 1.0, 1.0);
    pub const TRANSPARENT: Self = Self::new(0.0, 0.0, 0.0, 0.0);

    pub const fn new(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self {
            red,
            green,
            blue,
            alpha,
        }
    }

    pub const fn rgb(red: f32, green: f32, blue: f32) -> Self {
        Self::new(red, green, blue, 1.0)
    }

    pub const fn to_array(self) -> [f32; 4] {
        [self.red, self.green, self.blue, self.alpha]
    }

    /// Returns the D65 XYZ `Y` component.
    pub fn relative_luminance(self) -> f32 {
        dot(LINEAR_SRGB_TO_XYZ[1], [self.red, self.green, self.blue])
    }

    /// Interpolates each straight-alpha RGBA component. Values outside `[0, 1]` extrapolate.
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let start = 1.0 - t;
        Self::new(
            start * self.red + t * other.red,
            start * self.green + t * other.green,
            start * self.blue + t * other.blue,
            start * self.alpha + t * other.alpha,
        )
    }
}

impl Hsla {
    pub const fn new(hue: f32, saturation: f32, lightness: f32, alpha: f32) -> Self {
        Self {
            hue,
            saturation,
            lightness,
            alpha,
        }
    }
}

impl Hsva {
    pub const fn new(hue: f32, saturation: f32, value: f32, alpha: f32) -> Self {
        Self {
            hue,
            saturation,
            value,
            alpha,
        }
    }
}

impl Oklaba {
    pub const fn new(lightness: f32, a: f32, b: f32, alpha: f32) -> Self {
        Self { lightness, a, b, alpha }
    }
}

impl Oklcha {
    pub const fn new(lightness: f32, chroma: f32, hue: f32, alpha: f32) -> Self {
        Self {
            lightness,
            chroma,
            hue,
            alpha,
        }
    }
}

impl Xyza {
    pub const fn new(x: f32, y: f32, z: f32, alpha: f32) -> Self {
        Self { x, y, z, w: alpha }
    }

    pub const fn alpha(self) -> f32 {
        self.w
    }
}

macro_rules! impl_color_conversions {
    ($($space:ident => $method:ident),+ $(,)?) => {
        $(
            impl From<$space> for Color {
                fn from(color: $space) -> Self {
                    Self::$space(color)
                }
            }

            impl From<Color> for $space {
                fn from(color: Color) -> Self {
                    color.$method()
                }
            }
        )+
    };
}

impl_color_conversions!(
    Srgba => to_srgba,
    LinearRgba => to_linear_rgba,
    Hsla => to_hsla,
    Hsva => to_hsva,
    Oklaba => to_oklaba,
    Oklcha => to_oklcha,
    Xyza => to_xyza,
);

macro_rules! impl_conversion_via {
    ($source:ty, $target:ty, $intermediate:ty) => {
        impl From<$source> for $target {
            fn from(color: $source) -> Self {
                <$intermediate>::from(color).into()
            }
        }

        impl From<$target> for $source {
            fn from(color: $target) -> Self {
                <$intermediate>::from(color).into()
            }
        }
    };
}

impl_conversion_via!(Hsla, Hsva, Srgba);
impl_conversion_via!(Hsla, LinearRgba, Srgba);
impl_conversion_via!(Hsva, LinearRgba, Srgba);
impl_conversion_via!(LinearRgba, Oklcha, Oklaba);
impl_conversion_via!(Srgba, Oklaba, LinearRgba);
impl_conversion_via!(Srgba, Oklcha, LinearRgba);
impl_conversion_via!(Srgba, Xyza, LinearRgba);

impl From<Srgba> for LinearRgba {
    fn from(color: Srgba) -> Self {
        Self::new(
            srgb_to_linear(color.red),
            srgb_to_linear(color.green),
            srgb_to_linear(color.blue),
            color.alpha,
        )
    }
}

impl From<LinearRgba> for Srgba {
    fn from(color: LinearRgba) -> Self {
        Self::new(
            linear_to_srgb(color.red),
            linear_to_srgb(color.green),
            linear_to_srgb(color.blue),
            color.alpha,
        )
    }
}

/// The extended sRGB transfer curve reflects around zero for negative channels.
fn srgb_to_linear(channel: f32) -> f32 {
    let magnitude = channel.abs();
    if magnitude <= 0.04045 {
        channel / 12.92
    } else {
        ((magnitude + 0.055) / 1.055).powf(2.4).copysign(channel)
    }
}

fn linear_to_srgb(channel: f32) -> f32 {
    let magnitude = channel.abs();
    if magnitude <= 0.0031308 {
        12.92 * channel
    } else {
        (1.055 * magnitude.powf(1.0 / 2.4) - 0.055).copysign(channel)
    }
}

impl From<Srgba> for Hsla {
    /// Clips sRGB channels to `[0, 1]` before converting.
    fn from(color: Srgba) -> Self {
        let (hue, min, max) = srgb_hue_and_bounds(color);
        let lightness = (min + max) * 0.5;
        let saturation = if min == max {
            0.0
        } else {
            (max - min) / (min + max).min((1.0 - min) + (1.0 - max))
        };
        Self::new(hue, saturation, lightness, color.alpha)
    }
}

impl From<Hsla> for Srgba {
    fn from(color: Hsla) -> Self {
        let chroma = 2.0 * color.lightness.min(1.0 - color.lightness) * color.saturation;
        srgb_from_hue_chroma(color.hue, chroma, color.lightness - 0.5 * chroma, color.alpha)
    }
}

impl From<Srgba> for Hsva {
    /// Clips sRGB channels to `[0, 1]` before converting.
    fn from(color: Srgba) -> Self {
        let (hue, min, max) = srgb_hue_and_bounds(color);
        let saturation = if max == 0.0 { 0.0 } else { (max - min) / max };
        Self::new(hue, saturation, max, color.alpha)
    }
}

impl From<Hsva> for Srgba {
    fn from(color: Hsva) -> Self {
        let chroma = color.value * color.saturation;
        srgb_from_hue_chroma(color.hue, chroma, color.value - chroma, color.alpha)
    }
}

fn srgb_hue_and_bounds(color: Srgba) -> (f32, f32, f32) {
    let red = color.red.clamp(0.0, 1.0);
    let green = color.green.clamp(0.0, 1.0);
    let blue = color.blue.clamp(0.0, 1.0);
    let min = red.min(green).min(blue);
    let max = red.max(green).max(blue);
    let chroma = max - min;
    let sector = if chroma == 0.0 {
        0.0
    } else if max == red {
        (green - blue) / chroma
    } else if max == green {
        (blue - red) / chroma + 2.0
    } else {
        (red - green) / chroma + 4.0
    };
    (wrap_hue(sector * 60.0), min, max)
}

fn srgb_from_hue_chroma(hue: f32, chroma: f32, offset: f32, alpha: f32) -> Srgba {
    if chroma == 0.0 {
        return Srgba::new(offset, offset, offset, alpha);
    }

    let sector = wrap_hue(hue) / 60.0;
    let secondary = chroma * (1.0 - (sector % 2.0 - 1.0).abs());
    let (red, green, blue) = match sector as u8 {
        0 => (chroma, secondary, 0.0),
        1 => (secondary, chroma, 0.0),
        2 => (0.0, chroma, secondary),
        3 => (0.0, secondary, chroma),
        4 => (secondary, 0.0, chroma),
        _ => (chroma, 0.0, secondary),
    };
    Srgba::new(red + offset, green + offset, blue + offset, alpha)
}

fn wrap_hue(hue: f32) -> f32 {
    let wrapped = hue.rem_euclid(360.0);
    // A small negative angle can round up to 360 degrees in f32.
    if wrapped == 360.0 { 0.0 } else { wrapped }
}

// D65 matrices from https://www.w3.org/TR/css-color-4/#color-conversion-code.
const LINEAR_SRGB_TO_XYZ: [[f32; 3]; 3] = [
    [506752.0 / 1228815.0, 87881.0 / 245763.0, 12673.0 / 70218.0],
    [87098.0 / 409605.0, 175762.0 / 245763.0, 12673.0 / 175545.0],
    [7918.0 / 409605.0, 87881.0 / 737289.0, 1001167.0 / 1053270.0],
];

const XYZ_TO_LINEAR_SRGB: [[f32; 3]; 3] = [
    [12831.0 / 3959.0, -329.0 / 214.0, -1974.0 / 3959.0],
    [-851781.0 / 878810.0, 1648619.0 / 878810.0, 36519.0 / 878810.0],
    [705.0 / 12673.0, -2585.0 / 12673.0, 705.0 / 667.0],
];

fn dot([a, b, c]: [f32; 3], [x, y, z]: [f32; 3]) -> f32 {
    a * x + b * y + c * z
}

impl From<LinearRgba> for Xyza {
    fn from(color: LinearRgba) -> Self {
        let rgb = [color.red, color.green, color.blue];
        let [x, y, z] = LINEAR_SRGB_TO_XYZ.map(|row| dot(row, rgb));
        Self::new(x, y, z, color.alpha)
    }
}

impl From<Xyza> for LinearRgba {
    fn from(color: Xyza) -> Self {
        let xyz = [color.x, color.y, color.z];
        let [red, green, blue] = XYZ_TO_LINEAR_SRGB.map(|row| dot(row, xyz));
        Self::new(red, green, blue, color.w)
    }
}

// Linear sRGB and Oklab transforms from https://bottosson.github.io/posts/oklab/.
// Use f64 intermediates to retain precision when the matrix terms nearly cancel.
impl From<LinearRgba> for Oklaba {
    fn from(color: LinearRgba) -> Self {
        let [red, green, blue] = [color.red, color.green, color.blue].map(f64::from);
        let l = (0.412_221_470_8 * red + 0.536_332_536_3 * green + 0.051_445_992_9 * blue).cbrt();
        let m = (0.211_903_498_2 * red + 0.680_699_545_1 * green + 0.107_396_956_6 * blue).cbrt();
        let s = (0.088_302_461_9 * red + 0.281_718_837_6 * green + 0.629_978_700_5 * blue).cbrt();
        Self::new(
            (0.210_454_255_3 * l + 0.793_617_785 * m - 0.004_072_046_8 * s) as f32,
            (1.977_998_495_1 * l - 2.428_592_205 * m + 0.450_593_709_9 * s) as f32,
            (0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766 * s) as f32,
            color.alpha,
        )
    }
}

impl From<Oklaba> for LinearRgba {
    fn from(color: Oklaba) -> Self {
        let [lightness, a, b] = [color.lightness, color.a, color.b].map(f64::from);
        let l = (lightness + 0.396_337_777_4 * a + 0.215_803_757_3 * b).powi(3);
        let m = (lightness - 0.105_561_345_8 * a - 0.063_854_172_8 * b).powi(3);
        let s = (lightness - 0.089_484_177_5 * a - 1.291_485_548 * b).powi(3);
        Self::new(
            (4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s) as f32,
            (-1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s) as f32,
            (-0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701 * s) as f32,
            color.alpha,
        )
    }
}

impl From<Oklaba> for Oklcha {
    fn from(color: Oklaba) -> Self {
        let chroma = color.a.hypot(color.b);
        let hue = if chroma == 0.0 {
            0.0
        } else {
            wrap_hue(color.b.atan2(color.a).to_degrees())
        };
        Self::new(color.lightness, chroma, hue, color.alpha)
    }
}

impl From<Oklcha> for Oklaba {
    fn from(color: Oklcha) -> Self {
        let (a, b) = if color.chroma == 0.0 {
            (0.0, 0.0)
        } else {
            let (sin, cos) = wrap_hue(color.hue).to_radians().sin_cos();
            (color.chroma * cos, color.chroma * sin)
        };
        Self::new(color.lightness, a, b, color.alpha)
    }
}
