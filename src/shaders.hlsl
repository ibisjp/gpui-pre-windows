// Modified by ibis inc. for ibisOffice (2026-11-08): added the textured quad shaders at the end.
#include "alpha_correction.hlsl"

cbuffer GlobalParams: register(b0) {
    float4 gamma_ratios;
    float2 global_viewport_size;
    float grayscale_enhanced_contrast;
    float subpixel_enhanced_contrast;
    uint is_bgr;
    uint3 global_pad;
};

cbuffer BatchParams: register(b1) {
    uint batch_start_index;
    uint3 batch_pad;
};

Texture2D<float4> t_sprite: register(t0);
SamplerState s_sprite: register(s0);

struct SubpixelSpriteFragmentOutput {
    float4 foreground : SV_Target0;
    float4 alpha : SV_Target1;
};

struct Bounds {
    float2 origin;
    float2 size;
};

struct Corners {
    float top_left;
    float top_right;
    float bottom_right;
    float bottom_left;
};

struct Edges {
    float top;
    float right;
    float bottom;
    float left;
};

struct Hsla {
    float h;
    float s;
    float l;
    float a;
};

struct LinearColorStop {
    Hsla color;
    float percentage;
};

struct Background {
    // 0u is Solid
    // 1u is LinearGradient
    // 2u is PatternSlash
    uint tag;
    // 0u is sRGB linear color
    // 1u is Oklab color
    uint color_space;
    Hsla solid;
    float gradient_angle_or_pattern_height;
    LinearColorStop colors[2];
    uint pad;
};

struct GradientColor {
  float4 solid;
  float4 color0;
  float4 color1;
};

struct AtlasTextureId {
    uint index;
    uint kind;
};

struct AtlasBounds {
    int2 origin;
    int2 size;
};

struct AtlasTile {
    AtlasTextureId texture_id;
    uint tile_id;
    uint padding;
    AtlasBounds bounds;
};

struct TransformationMatrix {
    float2x2 rotation_scale;
    float2 translation;
};

static const float M_PI_F = 3.141592653f;
static const float3 GRAYSCALE_FACTORS = float3(0.2126f, 0.7152f, 0.0722f);

float4 to_device_position_impl(float2 position) {
    float2 device_position = position / global_viewport_size * float2(2.0, -2.0) + float2(-1.0, 1.0);
    return float4(device_position, 0., 1.);
}

float4 to_device_position(float2 unit_vertex, Bounds bounds) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    return to_device_position_impl(position);
}

float4 distance_from_clip_rect_impl(float2 position, Bounds clip_bounds) {
    float2 tl = position - clip_bounds.origin;
    float2 br = clip_bounds.origin + clip_bounds.size - position;
    return float4(tl.x, br.x, tl.y, br.y);
}

float4 distance_from_clip_rect(float2 unit_vertex, Bounds bounds, Bounds clip_bounds) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    return distance_from_clip_rect_impl(position, clip_bounds);
}

float4 distance_from_clip_rect_transformed(float2 unit_vertex, Bounds bounds, Bounds clip_bounds, TransformationMatrix transformation) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    float2 transformed = mul(position, transformation.rotation_scale) + transformation.translation;
    return distance_from_clip_rect_impl(transformed, clip_bounds);
}

// Convert linear RGB to sRGB
float3 linear_to_srgb(float3 color) {
    return pow(color, float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
}

// Convert sRGB to linear RGB
float3 srgb_to_linear(float3 color) {
    return pow(color, float3(2.2, 2.2, 2.2));
}

/// Hsla to linear RGBA conversion.
float4 hsla_to_rgba(Hsla hsla) {
    float h = hsla.h * 6.0; // Now, it's an angle but scaled in [0, 6) range
    float s = hsla.s;
    float l = hsla.l;
    float a = hsla.a;

    float c = (1.0 - abs(2.0 * l - 1.0)) * s;
    float x = c * (1.0 - abs(fmod(h, 2.0) - 1.0));
    float m = l - c / 2.0;

    float r = 0.0;
    float g = 0.0;
    float b = 0.0;

    if (h >= 0.0 && h < 1.0) {
        r = c;
        g = x;
        b = 0.0;
    } else if (h >= 1.0 && h < 2.0) {
        r = x;
        g = c;
        b = 0.0;
    } else if (h >= 2.0 && h < 3.0) {
        r = 0.0;
        g = c;
        b = x;
    } else if (h >= 3.0 && h < 4.0) {
        r = 0.0;
        g = x;
        b = c;
    } else if (h >= 4.0 && h < 5.0) {
        r = x;
        g = 0.0;
        b = c;
    } else {
        r = c;
        g = 0.0;
        b = x;
    }

    float4 rgba;
    rgba.x = (r + m);
    rgba.y = (g + m);
    rgba.z = (b + m);
    rgba.w = a;
    return rgba;
}

// Converts a sRGB color to the Oklab color space.
// Reference: https://bottosson.github.io/posts/oklab/#converting-from-linear-srgb-to-oklab
float4 srgb_to_oklab(float4 color) {
    // Convert non-linear sRGB to linear sRGB
    color = float4(srgb_to_linear(color.rgb), color.a);

    float l = 0.4122214708 * color.r + 0.5363325363 * color.g + 0.0514459929 * color.b;
    float m = 0.2119034982 * color.r + 0.6806995451 * color.g + 0.1073969566 * color.b;
    float s = 0.0883024619 * color.r + 0.2817188376 * color.g + 0.6299787005 * color.b;

    float l_ = pow(l, 1.0/3.0);
    float m_ = pow(m, 1.0/3.0);
    float s_ = pow(s, 1.0/3.0);

    return float4(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        color.a
    );
}

// Converts an Oklab color to the sRGB color space.
float4 oklab_to_srgb(float4 color) {
    float l_ = color.r + 0.3963377774 * color.g + 0.2158037573 * color.b;
    float m_ = color.r - 0.1055613458 * color.g - 0.0638541728 * color.b;
    float s_ = color.r - 0.0894841775 * color.g - 1.2914855480 * color.b;

    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;

    float3 linear_rgb = float3(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    );

    // Convert linear sRGB to non-linear sRGB
    return float4(linear_to_srgb(linear_rgb), color.a);
}

// This approximates the error function, needed for the gaussian integral
float2 erf(float2 x) {
    float2 s = sign(x);
    float2 a = abs(x);
    x = 1. + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
    x *= x;
    return s - s / (x * x);
}

float blur_along_x(float x, float y, float sigma, float corner, float2 half_size) {
    float delta = min(half_size.y - corner - abs(y), 0.);
    float curved = half_size.x - corner + sqrt(max(0., corner * corner - delta * delta));
    float2 integral = 0.5 + 0.5 * erf((x + float2(-curved, curved)) * (sqrt(0.5) / sigma));
    return integral.y - integral.x;
}

// A standard gaussian function, used for weighting samples
float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2. * sigma * sigma)) / (sqrt(2. * M_PI_F) * sigma);
}

float4 over(float4 below, float4 above) {
    float4 result;
    float alpha = above.a + below.a * (1.0 - above.a);
    result.rgb = (above.rgb * above.a + below.rgb * below.a * (1.0 - above.a)) / alpha;
    result.a = alpha;
    return result;
}

float2 to_tile_position(float2 unit_vertex, AtlasTile tile) {
    float2 atlas_size;
    t_sprite.GetDimensions(atlas_size.x, atlas_size.y);
    return (float2(tile.bounds.origin) + unit_vertex * float2(tile.bounds.size)) / atlas_size;
}

// Selects corner radius based on quadrant.
float pick_corner_radius(float2 center_to_point, Corners corner_radii) {
    if (center_to_point.x < 0.) {
        if (center_to_point.y < 0.) {
            return corner_radii.top_left;
        } else {
            return corner_radii.bottom_left;
        }
    } else {
        if (center_to_point.y < 0.) {
            return corner_radii.top_right;
        } else {
            return corner_radii.bottom_right;
        }
    }
}

float4 to_device_position_transformed(float2 unit_vertex, Bounds bounds,
                                      TransformationMatrix transformation) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    float2 transformed = mul(position, transformation.rotation_scale) + transformation.translation;
    float2 device_position = transformed / global_viewport_size * float2(2.0, -2.0) + float2(-1.0, 1.0);
    return float4(device_position, 0.0, 1.0);
}

// Implementation of quad signed distance field
float quad_sdf_impl(float2 corner_center_to_point, float corner_radius) {
    if (corner_radius == 0.0) {
        // Fast path for unrounded corners
        return max(corner_center_to_point.x, corner_center_to_point.y);
    } else {
        // Signed distance of the point from a quad that is inset by corner_radius
        // It is negative inside this quad, and positive outside
        float signed_distance_to_inset_quad =
            // 0 inside the inset quad, and positive outside
            length(max(float2(0.0, 0.0), corner_center_to_point)) +
            // 0 outside the inset quad, and negative inside
            min(0.0, max(corner_center_to_point.x, corner_center_to_point.y));

        return signed_distance_to_inset_quad - corner_radius;
    }
}

float quad_sdf(float2 pt, Bounds bounds, Corners corner_radii) {
    float2 half_size = bounds.size / 2.;
    float2 center = bounds.origin + half_size;
    float2 center_to_point = pt - center;
    float corner_radius = pick_corner_radius(center_to_point, corner_radii);
    float2 corner_to_point = abs(center_to_point) - half_size;
    float2 corner_center_to_point = corner_to_point + corner_radius;
    return quad_sdf_impl(corner_center_to_point, corner_radius);
}

GradientColor prepare_gradient_color(uint tag, uint color_space, Hsla solid, LinearColorStop colors[2]) {
    GradientColor output;
    if (tag == 0 || tag == 2 || tag == 3) {
        output.solid = hsla_to_rgba(solid);
    } else if (tag == 1) {
        output.color0 = hsla_to_rgba(colors[0].color);
        output.color1 = hsla_to_rgba(colors[1].color);

        // Prepare color space in vertex for avoid conversion
        // in fragment shader for performance reasons
        if (color_space == 1) {
            // Oklab
            output.color0 = srgb_to_oklab(output.color0);
            output.color1 = srgb_to_oklab(output.color1);
        }
    }

    return output;
}

float2x2 rotate2d(float angle) {
    float s = sin(angle);
    float c = cos(angle);
    return float2x2(c, -s, s, c);
}

float4 gradient_color(Background background,
                      float2 position,
                      Bounds bounds,
                      float4 solid_color, float4 color0, float4 color1) {
    float4 color;

    switch (background.tag) {
        case 0:
            color = solid_color;
            break;
        case 1: {
            // -90 degrees to match the CSS gradient angle.
            float gradient_angle = background.gradient_angle_or_pattern_height;
            float radians = (fmod(gradient_angle, 360.0) - 90.0) * (M_PI_F / 180.0);
            float2 direction = float2(cos(radians), sin(radians));

            // Expand the short side to be the same as the long side
            if (bounds.size.x > bounds.size.y) {
                direction.y *= bounds.size.y / bounds.size.x;
            } else {
                direction.x *=  bounds.size.x / bounds.size.y;
            }

            // Get the t value for the linear gradient with the color stop percentages.
            float2 half_size = bounds.size * 0.5;
            float2 center = bounds.origin + half_size;
            float2 center_to_point = position - center;
            float t = dot(center_to_point, direction) / length(direction);
            // Check the direct to determine the use x or y
            if (abs(direction.x) > abs(direction.y)) {
                t = (t + half_size.x) / bounds.size.x;
            } else {
                t = (t + half_size.y) / bounds.size.y;
            }

            // Adjust t based on the stop percentages
            t = (t - background.colors[0].percentage)
                / (background.colors[1].percentage
                - background.colors[0].percentage);
            t = clamp(t, 0.0, 1.0);

            switch (background.color_space) {
                case 0:
                    color = lerp(color0, color1, t);
                    break;
                case 1: {
                    float4 oklab_color = lerp(color0, color1, t);
                    color = oklab_to_srgb(oklab_color);
                    break;
                }
            }

            // Dither to reduce banding in gradients (especially dark/alpha).
            // Triangular-distributed noise breaks up 8-bit quantization steps.
            // ±2/255 for RGB (enough for dark-on-dark compositing),
            // ±3/255 for alpha (needs more because alpha × dark color = tiny steps).
            {
                float2 seed = position * 0.6180339887; // golden ratio spread
                float r1 = frac(sin(dot(seed, float2(12.9898, 78.233))) * 43758.5453);
                float r2 = frac(sin(dot(seed, float2(39.3460, 11.135))) * 24634.6345);
                float tri = r1 + r2 - 1.0; // triangular PDF, range [-1, +1]
                color.rgb += tri * 2.0 / 255.0;
                color.a   += tri * 3.0 / 255.0;
            }

            break;
        }
        case 2: {
            float gradient_angle_or_pattern_height = background.gradient_angle_or_pattern_height;
            float pattern_width = (gradient_angle_or_pattern_height / 65535.0f) / 255.0f;
            float pattern_interval = fmod(gradient_angle_or_pattern_height, 65535.0f) / 255.0f;
            float pattern_height = pattern_width + pattern_interval;
            float stripe_angle = M_PI_F / 4.0;
            float pattern_period = pattern_height * sin(stripe_angle);
            float2x2 rotation = rotate2d(stripe_angle);
            float2 relative_position = position - bounds.origin;
            float2 rotated_point = mul(relative_position, rotation);
            float pattern = fmod(rotated_point.x, pattern_period);
            float distance = min(pattern, pattern_period - pattern) - pattern_period * (pattern_width / pattern_height) /  2.0f;
            color = solid_color;
            color.a *= saturate(0.5 - distance);
            break;
        }
        case 3: {
            // checkerboard
            float size = background.gradient_angle_or_pattern_height;
            float2 relative_position = position - bounds.origin;

            float x_index = floor(relative_position.x / size);
            float y_index = floor(relative_position.y / size);
            float should_be_colored = (x_index + y_index) % 2.0;

            color = solid_color;
            color.a *= saturate(should_be_colored);
            break;
        }
    }

    return color;
}

// Returns the dash velocity of a corner given the dash velocity of the two
// sides, by returning the slower velocity (larger dashes).
//
// Since 0 is used for dash velocity when the border width is 0 (instead of
// +inf), this returns the other dash velocity in that case.
//
// An alternative to this might be to appropriately interpolate the dash
// velocity around the corner, but that seems overcomplicated.
float corner_dash_velocity(float dv1, float dv2) {
    if (dv1 == 0.0) {
        return dv2;
    } else if (dv2 == 0.0) {
        return dv1;
    } else {
        return min(dv1, dv2);
    }
}

// Returns alpha used to render antialiased dashes.
// `t` is within the dash when `fmod(t, period) < length`.
float dash_alpha(
    float t, float period, float length, float dash_velocity,
    float antialias_threshold
) {
    float half_period = period / 2.0;
    float half_length = length / 2.0;
    // Value in [-half_period, half_period]
    // The dash is in [-half_length, half_length]
    float centered = fmod(t + half_period - half_length, period) - half_period;
    // Signed distance for the dash, negative values are inside the dash
    float signed_distance = abs(centered) - half_length;
    // Antialiased alpha based on the signed distance
    return saturate(antialias_threshold - signed_distance / dash_velocity);
}

// This approximates distance to the nearest point to a quarter ellipse in a way
// that is sufficient for anti-aliasing when the ellipse is not very eccentric.
// The components of `point` are expected to be positive.
//
// Negative on the outside and positive on the inside.
float quarter_ellipse_sdf(float2 pt, float2 radii) {
    // Scale the space to treat the ellipse like a unit circle
    float2 circle_vec = pt / radii;
    float unit_circle_sdf = length(circle_vec) - 1.0;
    // Approximate up-scaling of the length by using the average of the radii.
    //
    // TODO: A better solution would be to use the gradient of the implicit
    // function for an ellipse to approximate a scaling factor.
    return unit_circle_sdf * (radii.x + radii.y) * -0.5;
}

/*
**
**              Quads
**
*/

struct Quad {
    uint order;
    uint border_style;
    Bounds bounds;
    Bounds content_mask;
    Background background;
    Hsla border_color;
    Corners corner_radii;
    Edges border_widths;
};

struct QuadVertexOutput {
    nointerpolation uint quad_id: TEXCOORD0;
    float4 position: SV_Position;
    nointerpolation float4 border_color: COLOR0;
    nointerpolation float4 background_solid: COLOR1;
    nointerpolation float4 background_color0: COLOR2;
    nointerpolation float4 background_color1: COLOR3;
    float4 clip_distance: SV_ClipDistance;
};

struct QuadFragmentInput {
    nointerpolation uint quad_id: TEXCOORD0;
    float4 position: SV_Position;
    nointerpolation float4 border_color: COLOR0;
    nointerpolation float4 background_solid: COLOR1;
    nointerpolation float4 background_color0: COLOR2;
    nointerpolation float4 background_color1: COLOR3;
};

StructuredBuffer<Quad> quads: register(t1);

QuadVertexOutput quad_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint quad_id = batch_start_index + instance_id;
    Quad quad = quads[quad_id];
    float4 device_position = to_device_position(unit_vertex, quad.bounds);

    GradientColor gradient = prepare_gradient_color(
        quad.background.tag,
        quad.background.color_space,
        quad.background.solid,
        quad.background.colors
    );
    float4 clip_distance = distance_from_clip_rect(unit_vertex, quad.bounds, quad.content_mask);
    float4 border_color = hsla_to_rgba(quad.border_color);

    QuadVertexOutput output;
    output.position = device_position;
    output.border_color = border_color;
    output.quad_id = quad_id;
    output.background_solid = gradient.solid;
    output.background_color0 = gradient.color0;
    output.background_color1 = gradient.color1;
    output.clip_distance = clip_distance;
    return output;
}

float4 quad_fragment(QuadFragmentInput input): SV_Target {
    Quad quad = quads[input.quad_id];
    float4 background_color = gradient_color(quad.background, input.position.xy, quad.bounds,
    input.background_solid, input.background_color0, input.background_color1);

    bool unrounded = quad.corner_radii.top_left == 0.0 &&
        quad.corner_radii.top_right == 0.0 &&
        quad.corner_radii.bottom_left == 0.0 &&
        quad.corner_radii.bottom_right == 0.0;

    // Fast path when the quad is not rounded and doesn't have any border
    if (quad.border_widths.top == 0.0 &&
        quad.border_widths.left == 0.0 &&
        quad.border_widths.right == 0.0 &&
        quad.border_widths.bottom == 0.0 &&
        unrounded) {
        return background_color;
    }

    float2 size = quad.bounds.size;
    float2 half_size = size / 2.;
    float2 the_point = input.position.xy - quad.bounds.origin;
    float2 center_to_point = the_point - half_size;

    // Signed distance field threshold for inclusion of pixels. 0.5 is the
    // minimum distance between the center of the pixel and the edge.
    const float antialias_threshold = 0.5;

    // Radius of the nearest corner
    float corner_radius = pick_corner_radius(center_to_point, quad.corner_radii);

    float2 border = float2(
        center_to_point.x < 0.0 ? quad.border_widths.left : quad.border_widths.right,
        center_to_point.y < 0.0 ? quad.border_widths.top : quad.border_widths.bottom
    );

    // 0-width borders are reduced so that `inner_sdf >= antialias_threshold`.
    // The purpose of this is to not draw antialiasing pixels in this case.
    float2 reduced_border = float2(
        border.x == 0.0 ? -antialias_threshold : border.x,
        border.y == 0.0 ? -antialias_threshold : border.y
    );

    // Vector from the corner of the quad bounds to the point, after mirroring
    // the point into the bottom right quadrant. Both components are <= 0.
    float2 corner_to_point = abs(center_to_point) - half_size;

    // Vector from the point to the center of the rounded corner's circle, also
    // mirrored into bottom right quadrant.
    float2 corner_center_to_point = corner_to_point + corner_radius;

    // Whether the nearest point on the border is rounded
    bool is_near_rounded_corner =
        corner_center_to_point.x >= 0.0 &&
        corner_center_to_point.y >= 0.0;

    // Vector from straight border inner corner to point.
    //
    // 0-width borders are turned into width -1 so that inner_sdf is > 1.0 near
    // the border. Without this, antialiasing pixels would be drawn.
    float2 straight_border_inner_corner_to_point = corner_to_point + reduced_border;

    // Whether the point is beyond the inner edge of the straight border
    bool is_beyond_inner_straight_border =
        straight_border_inner_corner_to_point.x > 0.0 ||
        straight_border_inner_corner_to_point.y > 0.0;

    // Whether the point is far enough inside the quad, such that the pixels are
    // not affected by the straight border.
    bool is_within_inner_straight_border =
        straight_border_inner_corner_to_point.x < -antialias_threshold &&
        straight_border_inner_corner_to_point.y < -antialias_threshold;

    // Fast path for points that must be part of the background
    if (is_within_inner_straight_border && !is_near_rounded_corner) {
        return background_color;
    }

    // Signed distance of the point to the outside edge of the quad's border
    float outer_sdf = quad_sdf_impl(corner_center_to_point, corner_radius);

    // Approximate signed distance of the point to the inside edge of the quad's
    // border. It is negative outside this edge (within the border), and
    // positive inside.
    //
    // This is not always an accurate signed distance:
    // * The rounded portions with varying border width use an approximation of
    //   nearest-point-on-ellipse.
    // * When it is quickly known to be outside the edge, -1.0 is used.
    float inner_sdf = 0.0;
    if (corner_center_to_point.x <= 0.0 || corner_center_to_point.y <= 0.0) {
        // Fast paths for straight borders
        inner_sdf = -max(straight_border_inner_corner_to_point.x,
                        straight_border_inner_corner_to_point.y);
    } else if (is_beyond_inner_straight_border) {
        // Fast path for points that must be outside the inner edge
        inner_sdf = -1.0;
    } else if (reduced_border.x == reduced_border.y) {
        // Fast path for circular inner edge.
        inner_sdf = -(outer_sdf + reduced_border.x);
    } else {
        float2 ellipse_radii = max(float2(0.0, 0.0), float2(corner_radius, corner_radius) - reduced_border);
        inner_sdf = quarter_ellipse_sdf(corner_center_to_point, ellipse_radii);
    }

    // Negative when inside the border
    float border_sdf = max(inner_sdf, outer_sdf);

    float4 color = background_color;
    if (border_sdf < antialias_threshold) {
        float4 border_color = input.border_color;
        // Dashed border logic when border_style == 1
        if (quad.border_style == 1) {
            // Position along the perimeter in "dash space", where each dash
            // period has length 1
            float t = 0.0;

            // Total number of dash periods, so that the dash spacing can be
            // adjusted to evenly divide it
            float max_t = 0.0;

            // Border width is proportional to dash size. This is the behavior
            // used by browsers, but also avoids dashes from different segments
            // overlapping when dash size is smaller than the border width.
            //
            // Dash pattern: (2 * border width) dash, (1 * border width) gap
            const float dash_length_per_width = 2.0;
            const float dash_gap_per_width = 1.0;
            const float dash_period_per_width = dash_length_per_width + dash_gap_per_width;

            // Since the dash size is determined by border width, the density of
            // dashes varies. Multiplying a pixel distance by this returns a
            // position in dash space - it has units (dash period / pixels). So
            // a dash velocity of (1 / 10) is 1 dash every 10 pixels.
            float dash_velocity = 0.0;

            // Dividing this by the border width gives the dash velocity
            const float dv_numerator = 1.0 / dash_period_per_width;

            if (unrounded) {
                // When corners aren't rounded, the dashes are separately laid
                // out on each straight line, rather than around the whole
                // perimeter. This way each line starts and ends with a dash.
                bool is_horizontal = corner_center_to_point.x < corner_center_to_point.y;
                // Choosing the right border width for dashed borders.
                // TODO: A better solution exists taking a look at the whole file.
                // this does not fix single dashed borders at the corners
                float2 dashed_border = float2(
                    max(quad.border_widths.bottom, quad.border_widths.top),
                    max(quad.border_widths.right, quad.border_widths.left)
                );
                float border_width = is_horizontal ? dashed_border.x : dashed_border.y;
                dash_velocity = dv_numerator / border_width;
                t = is_horizontal ? the_point.x : the_point.y;
                t *= dash_velocity;
                max_t = is_horizontal ? size.x : size.y;
                max_t *= dash_velocity;
            } else {
                // When corners are rounded, the dashes are laid out clockwise
                // around the whole perimeter.

                float r_tr = quad.corner_radii.top_right;
                float r_br = quad.corner_radii.bottom_right;
                float r_bl = quad.corner_radii.bottom_left;
                float r_tl = quad.corner_radii.top_left;

                float w_t = quad.border_widths.top;
                float w_r = quad.border_widths.right;
                float w_b = quad.border_widths.bottom;
                float w_l = quad.border_widths.left;

                // Straight side dash velocities
                float dv_t = w_t <= 0.0 ? 0.0 : dv_numerator / w_t;
                float dv_r = w_r <= 0.0 ? 0.0 : dv_numerator / w_r;
                float dv_b = w_b <= 0.0 ? 0.0 : dv_numerator / w_b;
                float dv_l = w_l <= 0.0 ? 0.0 : dv_numerator / w_l;

                // Straight side lengths in dash space
                float s_t = (size.x - r_tl - r_tr) * dv_t;
                float s_r = (size.y - r_tr - r_br) * dv_r;
                float s_b = (size.x - r_br - r_bl) * dv_b;
                float s_l = (size.y - r_bl - r_tl) * dv_l;

                float corner_dash_velocity_tr = corner_dash_velocity(dv_t, dv_r);
                float corner_dash_velocity_br = corner_dash_velocity(dv_b, dv_r);
                float corner_dash_velocity_bl = corner_dash_velocity(dv_b, dv_l);
                float corner_dash_velocity_tl = corner_dash_velocity(dv_t, dv_l);

                // Corner lengths in dash space
                float c_tr = r_tr * (M_PI_F / 2.0) * corner_dash_velocity_tr;
                float c_br = r_br * (M_PI_F / 2.0) * corner_dash_velocity_br;
                float c_bl = r_bl * (M_PI_F / 2.0) * corner_dash_velocity_bl;
                float c_tl = r_tl * (M_PI_F / 2.0) * corner_dash_velocity_tl;

                // Cumulative dash space upto each segment
                float upto_tr = s_t;
                float upto_r = upto_tr + c_tr;
                float upto_br = upto_r + s_r;
                float upto_b = upto_br + c_br;
                float upto_bl = upto_b + s_b;
                float upto_l = upto_bl + c_bl;
                float upto_tl = upto_l + s_l;
                max_t = upto_tl + c_tl;

                if (is_near_rounded_corner) {
                    float radians = atan2(corner_center_to_point.y, corner_center_to_point.x);
                    float corner_t = radians * corner_radius;

                    if (center_to_point.x >= 0.0) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = corner_dash_velocity_tr;
                            // Subtracted because radians is pi/2 to 0 when
                            // going clockwise around the top right corner,
                            // since the y axis has been flipped
                            t = upto_r - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_br;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the bottom-right corner
                            t = upto_br + corner_t * dash_velocity;
                        }
                    } else {
                        if (center_to_point.y >= 0.0) {
                            dash_velocity = corner_dash_velocity_bl;
                            // Subtracted because radians is pi/1 to 0 when
                            // going clockwise around the bottom-left corner,
                            // since the x axis has been flipped
                            t = upto_l - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_tl;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the top-left corner, since both
                            // axis were flipped
                            t = upto_tl + corner_t * dash_velocity;
                        }
                    }
                } else {
                    // Straight borders
                    bool is_horizontal = corner_center_to_point.x < corner_center_to_point.y;
                    if (is_horizontal) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = dv_t;
                            t = (the_point.x - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_b;
                            t = upto_bl - (the_point.x - r_bl) * dash_velocity;
                        }
                    } else {
                        if (center_to_point.x < 0.0) {
                            dash_velocity = dv_l;
                            t = upto_tl - (the_point.y - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_r;
                            t = upto_r + (the_point.y - r_tr) * dash_velocity;
                        }
                    }
                }
            }
            float dash_length = dash_length_per_width / dash_period_per_width;
            float desired_dash_gap = dash_gap_per_width / dash_period_per_width;

            // Straight borders should start and end with a dash, so max_t is
            // reduced to cause this.
            max_t -= unrounded ? dash_length : 0.0;
            if (max_t >= 1.0) {
                // Adjust dash gap to evenly divide max_t
                float dash_count = floor(max_t);
                float dash_period = max_t / dash_count;
                border_color.a *= dash_alpha(t, dash_period, dash_length, dash_velocity, antialias_threshold);
            } else if (unrounded) {
                // When there isn't enough space for the full gap between the
                // two start / end dashes of a straight border, reduce gap to
                // make them fit.
                float dash_gap = max_t - dash_length;
                if (dash_gap > 0.0) {
                    float dash_period = dash_length + dash_gap;
                    border_color.a *= dash_alpha(t, dash_period, dash_length, dash_velocity, antialias_threshold);
                }
            }
        }

        // Blend the border on top of the background and then linearly interpolate
        // between the two as we slide inside the background.
        float4 blended_border = over(background_color, border_color);
        color = lerp(background_color, blended_border,
                    saturate(antialias_threshold - inner_sdf));
    }

    return color * float4(1.0, 1.0, 1.0, saturate(antialias_threshold - outer_sdf));
}

/*
**
**              Shadows
**
*/

struct Shadow {
    uint order;
    float blur_radius;
    Bounds bounds;
    Corners corner_radii;
    Bounds content_mask;
    Hsla color;
    Bounds element_bounds;
    Corners element_corner_radii;
    uint inset;
    uint pad; // align to 8 bytes
};

struct ShadowVertexOutput {
    nointerpolation uint shadow_id: TEXCOORD0;
    float4 position: SV_Position;
    nointerpolation float4 color: COLOR;
    float4 clip_distance: SV_ClipDistance;
};

struct ShadowFragmentInput {
  nointerpolation uint shadow_id: TEXCOORD0;
  float4 position: SV_Position;
  nointerpolation float4 color: COLOR;
};

StructuredBuffer<Shadow> shadows: register(t1);

ShadowVertexOutput shadow_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint shadow_id = batch_start_index + instance_id;
    Shadow shadow = shadows[shadow_id];

    Bounds bounds;
    if (shadow.inset != 0u) {
        bounds = shadow.element_bounds;
    } else {
        // Leave room for the gaussian tail outside the shadow rect.
        float margin = 3.0 * shadow.blur_radius;
        bounds = shadow.bounds;
        bounds.origin -= margin;
        bounds.size += 2.0 * margin;
    }

    float4 device_position = to_device_position(unit_vertex, bounds);
    float4 clip_distance = distance_from_clip_rect(unit_vertex, bounds, shadow.content_mask);
    float4 color = hsla_to_rgba(shadow.color);

    ShadowVertexOutput output;
    output.position = device_position;
    output.color = color;
    output.shadow_id = shadow_id;
    output.clip_distance = clip_distance;

    return output;
}

float4 shadow_fragment(ShadowFragmentInput input): SV_TARGET {
    Shadow shadow = shadows[input.shadow_id];

    float2 half_size = shadow.bounds.size / 2.;
    float2 center = shadow.bounds.origin + half_size;
    float2 point0 = input.position.xy - center;
    float corner_radius = pick_corner_radius(point0, shadow.corner_radii);

    float alpha;
    if (shadow.blur_radius == 0.) {
        float distance = quad_sdf(input.position.xy, shadow.bounds, shadow.corner_radii);
        alpha = saturate(0.5 - distance);
    } else {
        // The signal is only non-zero in a limited range, so don't waste samples
        float low = point0.y - half_size.y;
        float high = point0.y + half_size.y;
        float start = clamp(-3. * shadow.blur_radius, low, high);
        float end = clamp(3. * shadow.blur_radius, low, high);

        // Accumulate samples (we can get away with surprisingly few samples)
        float step = (end - start) / 4.;
        float y = start + step * 0.5;
        alpha = 0.;
        for (int i = 0; i < 4; i++) {
            alpha += blur_along_x(point0.x, point0.y - y, shadow.blur_radius,
                                corner_radius, half_size) *
                    gaussian(y, shadow.blur_radius) * step;
            y += step;
        }
    }

    if (shadow.inset != 0u) {
        // The inset shadow is the complement of the (blurred) hole rect, clipped to the element.
        // `saturate(0.5 - d)` gives a 1-pixel antialiased edge: d <= -0.5 -> 1, d >= 0.5 -> 0.
        alpha = 1.0 - alpha;
        float element_distance = quad_sdf(input.position.xy, shadow.element_bounds,
                                          shadow.element_corner_radii);
        alpha *= saturate(0.5 - element_distance);
    }

    return input.color * float4(1., 1., 1., alpha);
}

/*
**
**              Path Rasterization
**
*/

struct PathRasterizationSprite {
    float2 xy_position;
    float2 st_position;
    Background color;
    Bounds bounds;
};

StructuredBuffer<PathRasterizationSprite> path_rasterization_sprites: register(t1);

struct PathVertexOutput {
    float4 position: SV_Position;
    float2 st_position: TEXCOORD0;
    nointerpolation uint vertex_id: TEXCOORD1;
    float4 clip_distance: SV_ClipDistance;
};

struct PathFragmentInput {
    float4 position: SV_Position;
    float2 st_position: TEXCOORD0;
    nointerpolation uint vertex_id: TEXCOORD1;
};

PathVertexOutput path_rasterization_vertex(uint vertex_id: SV_VertexID) {
    PathRasterizationSprite sprite = path_rasterization_sprites[vertex_id];

    PathVertexOutput output;
    output.position = to_device_position_impl(sprite.xy_position);
    output.st_position = sprite.st_position;
    output.vertex_id = vertex_id;
    output.clip_distance = distance_from_clip_rect_impl(sprite.xy_position, sprite.bounds);

    return output;
}

float4 path_rasterization_fragment(PathFragmentInput input): SV_Target {
    float2 dx = ddx(input.st_position);
    float2 dy = ddy(input.st_position);
    PathRasterizationSprite sprite = path_rasterization_sprites[input.vertex_id];

    Background background = sprite.color;
    Bounds bounds = sprite.bounds;

    float alpha;
    if (length(float2(dx.x, dy.x))) {
        alpha = 1.0;
    } else {
        float2 gradient = 2.0 * input.st_position.xx * float2(dx.x, dy.x) - float2(dx.y, dy.y);
        float f = input.st_position.x * input.st_position.x - input.st_position.y;
        float distance = f / length(gradient);
        alpha = saturate(0.5 - distance);
    }

    GradientColor gradient = prepare_gradient_color(
        background.tag, background.color_space, background.solid, background.colors);

    float4 color = gradient_color(background, input.position.xy, bounds,
        gradient.solid, gradient.color0, gradient.color1);
    return float4(color.rgb * color.a * alpha, alpha * color.a);
}

/*
**
**              Path Sprites
**
*/

struct PathSprite {
    Bounds bounds;
};

struct PathSpriteVertexOutput {
    float4 position: SV_Position;
    float2 texture_coords: TEXCOORD0;
};

StructuredBuffer<PathSprite> path_sprites: register(t1);

PathSpriteVertexOutput path_sprite_vertex(uint vertex_id: SV_VertexID, uint sprite_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    PathSprite sprite = path_sprites[sprite_id];

    // Don't apply content mask because it was already accounted for when rasterizing the path
    float4 device_position = to_device_position(unit_vertex, sprite.bounds);

    float2 screen_position = sprite.bounds.origin + unit_vertex * sprite.bounds.size;
    float2 texture_coords = screen_position / global_viewport_size;

    PathSpriteVertexOutput output;
    output.position = device_position;
    output.texture_coords = texture_coords;
    return output;
}

float4 path_sprite_fragment(PathSpriteVertexOutput input): SV_Target {
    return t_sprite.Sample(s_sprite, input.texture_coords);
}

/*
**
**              Underlines
**
*/

struct Underline {
    uint order;
    uint pad;
    Bounds bounds;
    Bounds content_mask;
    Hsla color;
    float thickness;
    uint wavy;
};

struct UnderlineVertexOutput {
  nointerpolation uint underline_id: TEXCOORD0;
  float4 position: SV_Position;
  nointerpolation float4 color: COLOR;
  float4 clip_distance: SV_ClipDistance;
};

struct UnderlineFragmentInput {
  nointerpolation uint underline_id: TEXCOORD0;
  float4 position: SV_Position;
  nointerpolation float4 color: COLOR;
};

StructuredBuffer<Underline> underlines: register(t1);

UnderlineVertexOutput underline_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint underline_id = batch_start_index + instance_id;
    Underline underline = underlines[underline_id];
    float4 device_position = to_device_position(unit_vertex, underline.bounds);
    float4 clip_distance = distance_from_clip_rect(unit_vertex, underline.bounds,
                                                    underline.content_mask);
    float4 color = hsla_to_rgba(underline.color);

    UnderlineVertexOutput output;
    output.position = device_position;
    output.color = color;
    output.underline_id = underline_id;
    output.clip_distance = clip_distance;
    return output;
}

float4 underline_fragment(UnderlineFragmentInput input): SV_Target {
    const float WAVE_FREQUENCY = 2.0;
    const float WAVE_HEIGHT_RATIO = 0.8;

    Underline underline = underlines[input.underline_id];
    if (underline.wavy) {
        float half_thickness = underline.thickness * 0.5;
        float2 origin = underline.bounds.origin;

        float2 st = ((input.position.xy - origin) / underline.bounds.size.y) - float2(0., 0.5);
        float frequency = (M_PI_F * WAVE_FREQUENCY * underline.thickness) / underline.bounds.size.y;
        float amplitude = (underline.thickness * WAVE_HEIGHT_RATIO) / underline.bounds.size.y;

        float sine = sin(st.x * frequency) * amplitude;
        float dSine = cos(st.x * frequency) * amplitude * frequency;
        float distance = (st.y - sine) / sqrt(1. + dSine * dSine);
        float distance_in_pixels = distance * underline.bounds.size.y;
        float distance_from_top_border = distance_in_pixels - half_thickness;
        float distance_from_bottom_border = distance_in_pixels + half_thickness;
        float alpha = saturate(
            0.5 - max(-distance_from_bottom_border, distance_from_top_border));
        return input.color * float4(1., 1., 1., alpha);
    } else {
        return input.color;
    }
}

/*
**
**              Monochrome sprites
**
*/

struct MonochromeSprite {
    uint order;
    uint pad;
    Bounds bounds;
    Bounds content_mask;
    Hsla color;
    AtlasTile tile;
    TransformationMatrix transformation;
    // Modified by ibis inc. (#365): the turned rectangle the sprite is cut to (gpui's TurnedClip: its middle and half sides, then the cosine and sine of its turn).
    Bounds clip_box;
    Bounds clip_turn;
};

struct MonochromeSpriteVertexOutput {
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    nointerpolation float4 color: COLOR;
    float4 clip_distance: SV_ClipDistance0;
    float4 turned_distance: SV_ClipDistance1;
};

struct MonochromeSpriteFragmentInput {
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    nointerpolation float4 color: COLOR;
    float4 clip_distance: SV_ClipDistance0;
    float4 turned_distance: SV_ClipDistance1;
};

// Modified by ibis inc. (#365): how far a corner of the sprite (where it is drawn) is inside each side of the turned rectangle it is cut to (a distance is linear in the
// position, so the clip is exact); all 1 when there is no cut (a half side below zero).
float4 distance_from_turned_clip(float2 unit_vertex, Bounds bounds, TransformationMatrix transformation, Bounds clip_box, Bounds clip_turn) {
    if (clip_box.size.x < 0.0 || clip_box.size.y < 0.0) {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    float2 position = unit_vertex * bounds.size + bounds.origin;
    float2 p = mul(position, transformation.rotation_scale) + transformation.translation;
    float2 d = p - clip_box.origin;
    float u = clip_turn.origin.x * d.x + clip_turn.origin.y * d.y;
    float v = -clip_turn.origin.y * d.x + clip_turn.origin.x * d.y;
    return float4(clip_box.size.x + u, clip_box.size.x - u, clip_box.size.y + v, clip_box.size.y - v);
}

StructuredBuffer<MonochromeSprite> mono_sprites: register(t1);

MonochromeSpriteVertexOutput monochrome_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint sprite_id = batch_start_index + instance_id;
    MonochromeSprite sprite = mono_sprites[sprite_id];
    float4 device_position =
        to_device_position_transformed(unit_vertex, sprite.bounds, sprite.transformation);
    float4 clip_distance = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.transformation);
    float2 tile_position = to_tile_position(unit_vertex, sprite.tile);
    float4 color = hsla_to_rgba(sprite.color);

    MonochromeSpriteVertexOutput output;
    output.position = device_position;
    output.tile_position = tile_position;
    output.color = color;
    output.clip_distance = clip_distance;
    output.turned_distance = distance_from_turned_clip(unit_vertex, sprite.bounds, sprite.transformation, sprite.clip_box, sprite.clip_turn);
    return output;
}

float4 monochrome_sprite_fragment(MonochromeSpriteFragmentInput input): SV_Target {
    float sample = t_sprite.Sample(s_sprite, input.tile_position).r;
    float alpha_corrected = apply_contrast_and_gamma_correction(sample, input.color.rgb, grayscale_enhanced_contrast, gamma_ratios);
    return float4(input.color.rgb, input.color.a * alpha_corrected);
}

MonochromeSpriteVertexOutput subpixel_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    return monochrome_sprite_vertex(vertex_id, instance_id);
}

SubpixelSpriteFragmentOutput subpixel_sprite_fragment(MonochromeSpriteFragmentInput input) {
    float3 sample = t_sprite.Sample(s_sprite, input.tile_position).rgb;
    if (is_bgr) {
        sample = sample.bgr;
    }
    float3 alpha_corrected = apply_contrast_and_gamma_correction3(sample, input.color.rgb, subpixel_enhanced_contrast, gamma_ratios);

    SubpixelSpriteFragmentOutput output;
    output.foreground = float4(input.color.rgb, 1.0f);
    output.alpha = float4(input.color.a * alpha_corrected, 1.0f);
    return output;
}

/*
**
**              Polychrome sprites
**
*/

struct PolychromeSprite {
    uint order;
    uint flip;
    uint grayscale;
    float opacity;
    float rotation;
    uint rotation_pad;
    float uv_left;
    float uv_top;
    float uv_width;
    float uv_height;
    uint color_kind;
    float color_params[16];
    uint color_pad;
    uint shape_start;
    uint shape_count;
    float soft_shift;
    float soft_sigma;
    Bounds bounds;
    Bounds content_mask;
    Corners corner_radii;
    AtlasTile tile;
};

struct PolychromeSpriteVertexOutput {
    nointerpolation uint sprite_id: TEXCOORD0;
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    float4 clip_distance: SV_ClipDistance;
};

struct PolychromeSpriteFragmentInput {
    nointerpolation uint sprite_id: TEXCOORD0;
    float4 position: SV_Position;
    float2 tile_position: POSITION;
};

StructuredBuffer<PolychromeSprite> poly_sprites: register(t1);
// The points of the outlines pictures are cut to: (x, y in 0..1 of the frame, 1 on the first point of a contour, 0) (ibis K0119 B).
StructuredBuffer<float4> shape_points: register(t2);

// The normal distribution's cumulative function (the error function by Abramowitz and Stegun 7.1.26, within 1.5e-7).
float soft_phi(float z) {
    float x = abs(z) * 0.70710678;
    float t = 1.0 / (1.0 + 0.3275911 * x);
    float erf_x = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
    return 0.5 * (1.0 + (z < 0.0 ? -erf_x : erf_x));
}

// The color transform of a picture: a kind and its coefficients (ibis K0119 stage 3). A new transform is a new case here.
float4 apply_color_transform(uint kind, float color_params[16], float4 sample) {
    if (kind == 1u) {
        // A 3 x 3 matrix (rows) and an offset on the straight colors (the sprite's colors are not multiplied by the alpha: the pipeline blends with the source's alpha); the alpha is kept.
        float3 rgb = sample.rgb;
        float3 out_rgb = float3(
            color_params[0] * rgb.x + color_params[1] * rgb.y + color_params[2] * rgb.z,
            color_params[3] * rgb.x + color_params[4] * rgb.y + color_params[5] * rgb.z,
            color_params[6] * rgb.x + color_params[7] * rgb.y + color_params[8] * rgb.z);
        out_rgb += float3(color_params[9], color_params[10], color_params[11]);
        return float4(saturate(out_rgb), sample.a);
    }
    if (kind == 2u) {
        // An opacity from the color: the weighted sum of red, green, blue and a constant, kept between 0 and 1, multiplies the alpha.
        // (Only the opacity changes, as the sprite's own opacity does: the colors are as they are.)
        // (`color_params[4]`: a transparency after it, ibisOffice #365.)
        float m = saturate(color_params[0] * sample.r + color_params[1] * sample.g + color_params[2] * sample.b + color_params[3]) * (1.0 - color_params[4]);
        return float4(sample.rgb, sample.a * m);
    }
    if (kind == 3u) {
        // A CMYK press's look (see `ColorTransform::cmyk`): split into the four inks, keep them to the ink limit, make the colors again on the paper.
        float3 cmy = 1.0 - sample.rgb;
        float k = saturate(color_params[0]) * min(cmy.x, min(cmy.y, cmy.z));
        float d = max(1.0 - k, 1e-6);
        float3 ink = (cmy - k) / d;
        float total = ink.x + ink.y + ink.z + k;
        if (total > color_params[1] && total > 1e-6) {
            float f = max(color_params[1] / total, 0.0);
            ink *= f;
            k *= f;
        }
        float lift = saturate(color_params[5]);
        float3 paper = float3(color_params[2], color_params[3], color_params[4]);
        return float4(lift + (1.0 - lift) * paper * (1.0 - ink) * (1.0 - k), sample.a);
    }
    if (kind == 5u) {
        // A matrix (as kind 1) and an opacity from the color the pixel had before it (params 12..15: red, green, blue weights and a constant, kept between 0 and 1, multiply the alpha).
        float3 rgb = sample.rgb;
        float3 out_rgb = float3(
            color_params[0] * rgb.x + color_params[1] * rgb.y + color_params[2] * rgb.z,
            color_params[3] * rgb.x + color_params[4] * rgb.y + color_params[5] * rgb.z,
            color_params[6] * rgb.x + color_params[7] * rgb.y + color_params[8] * rgb.z);
        out_rgb += float3(color_params[9], color_params[10], color_params[11]);
        float m = saturate(color_params[12] * rgb.x + color_params[13] * rgb.y + color_params[14] * rgb.z + color_params[15]);
        return float4(saturate(out_rgb), sample.a * m);
    }
    if (kind == 4u) {
        // A color changed into another (see `ColorTransform::color_change`): the nearer to the color (params 0..2), the more of the other (3..5); the same blend as the SVG filter this replaces.
        float3 nearness = min(abs(sample.rgb - float3(color_params[0], color_params[1], color_params[2])) * color_params[6], 1.0);
        float m = saturate(nearness.x + nearness.y + nearness.z);
        float swap_a = sample.a * (1.0 - m);
        float keep_a = sample.a * m;
        float out_a = swap_a + keep_a * (1.0 - swap_a);
        if (out_a <= 0.0) {
            return float4(0.0, 0.0, 0.0, 0.0);
        }
        float3 to = float3(color_params[3], color_params[4], color_params[5]);
        return float4(saturate((to * swap_a + sample.rgb * keep_a * (1.0 - swap_a)) / out_a), out_a);
    }
    return sample;
}

PolychromeSpriteVertexOutput polychrome_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint sprite_id = batch_start_index + instance_id;
    PolychromeSprite sprite = poly_sprites[sprite_id];
    // A turned sprite is drawn on a quad one pixel wider on every side, so its edges can be smoothed (ibis K0119).
    float2 unit_vertex_wide = unit_vertex;
    float2 center = sprite.bounds.origin + sprite.bounds.size * 0.5;
    float2 position;
    if (sprite.rotation != 0.0) {
        unit_vertex_wide = (unit_vertex * (sprite.bounds.size + 2.0) - 1.0) / sprite.bounds.size;
        float2 local = sprite.bounds.origin + unit_vertex_wide * sprite.bounds.size - center;
        float s, c;
        sincos(sprite.rotation, s, c);
        position = center + float2(local.x * c - local.y * s, local.x * s + local.y * c);
    } else {
        position = unit_vertex * sprite.bounds.size + sprite.bounds.origin;
    }
    float4 device_position = to_device_position_impl(position);
    float4 clip_distance = distance_from_clip_rect_impl(position, sprite.content_mask);
    float2 unit_tile = unit_vertex_wide;
    if ((sprite.flip & 1u) != 0u) { unit_tile.x = 1.0 - unit_tile.x; }
    if ((sprite.flip & 2u) != 0u) { unit_tile.y = 1.0 - unit_tile.y; }
    unit_tile = float2(sprite.uv_left, sprite.uv_top) + unit_tile * float2(sprite.uv_width, sprite.uv_height);
    float2 tile_position = to_tile_position(unit_tile, sprite.tile);

    PolychromeSpriteVertexOutput output;
    output.position = device_position;
    output.tile_position = tile_position;
    output.sprite_id = sprite_id;
    output.clip_distance = clip_distance;
    return output;
}

// A texel of a picture with its grayscale and color transform.
float4 transformed_texel(PolychromeSprite sprite, int2 texel) {
    float4 c = t_sprite.Load(int3(texel, 0));
    if (sprite.grayscale != 0u) {
        c = float4(dot(c.rgb, GRAYSCALE_FACTORS).xxx, c.a);
    }
    return apply_color_transform(sprite.color_kind, sprite.color_params, c);
}

// The opacity of a color made transparent (kinds 2 and 5: a color cleared, a matrix with an opacity from the color) is worked out on each of the four texels before they are blended, as Office clears the picture's own pixels before it is scaled: blended first, the cleared color's neighbours mixed with it made a fringe of colors that are not cleared (ibis #365; modified by ibis inc.).
// The four texels' colors are weighted by their opacity (premultiplied) and by the bilinear weights of `uv`, inside the tile.
float4 transformed_bilinear(PolychromeSprite sprite, float2 uv, float2 atlas_size) {
    int2 lo = sprite.tile.bounds.origin;
    int2 hi = lo + max(sprite.tile.bounds.size, int2(1, 1)) - int2(1, 1);
    float2 p = uv * atlas_size - 0.5;
    float2 base = floor(p);
    float2 f = p - base;
    int2 i0 = int2(base);
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            float4 c = transformed_texel(sprite, clamp(i0 + int2(dx, dy), lo, hi));
            float w = (dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y);
            sum += float4(c.rgb * c.a, c.a) * w;
        }
    }
    return sum.a > 1e-6 ? float4(sum.rgb / sum.a, sum.a) : float4(0.0, 0.0, 0.0, 0.0);
}

float4 polychrome_sprite_fragment(PolychromeSpriteFragmentInput input): SV_Target {
    PolychromeSprite sprite = poly_sprites[input.sprite_id];
    // Not outside the tile's own texels (half a texel in): a picture enlarged, or a turned one's edge, does not take the neighbouring tile's colors (ibis K0119); nor outside the part of a cropped picture that shows (uv_*): what was cut away gives no color to its edge (ibis K0192).
    float2 atlas_size;
    t_sprite.GetDimensions(atlas_size.x, atlas_size.y);
    float2 shown_min = float2(sprite.tile.bounds.origin) + float2(sprite.uv_left, sprite.uv_top) * float2(sprite.tile.bounds.size);
    float2 shown_max = shown_min + float2(sprite.uv_width, sprite.uv_height) * float2(sprite.tile.bounds.size);
    float2 tile_min = (shown_min + 0.5) / atlas_size;
    float2 tile_max = (shown_max - 0.5) / atlas_size;
    float4 sample = t_sprite.Sample(s_sprite, clamp(input.tile_position, tile_min, max(tile_min, tile_max)));
    float2 pixel = input.position.xy;
    if (sprite.rotation != 0.0) {
        float2 center = sprite.bounds.origin + sprite.bounds.size * 0.5;
        float2 local = pixel - center;
        float s, c;
        sincos(-sprite.rotation, s, c);
        pixel = center + float2(local.x * c - local.y * s, local.x * s + local.y * c);
    }
    float distance = quad_sdf(pixel, sprite.bounds, sprite.corner_radii);
    if (sprite.shape_count > 0u) {
        // Cut to an outline (a table range: a header, the points, a grid of cells, the cells' edge lists: see `ShapeTable`): the distance to the nearest edge of the pixel's
        // cell, negative inside; inside by the even-odd rule from the middle of the cell's left side (inside or not as the table says) and the edges the way to the pixel crosses.
        float4 header = shape_points[sprite.shape_start];
        uint point_count = (uint)header.x;
        uint grid = (uint)header.y;
        uint points0 = sprite.shape_start + 1u;
        uint cells0 = points0 + point_count;
        uint list0 = cells0 + grid * grid;
        float2 origin = sprite.bounds.origin;
        float2 size = sprite.bounds.size;
        float2 u = (pixel - origin) / size;
        int2 cell = clamp(int2(floor(u * (float)grid)), int2(0, 0), int2((int)grid - 1, (int)grid - 1));
        float4 cell_data = shape_points[cells0 + (uint)cell.y * grid + (uint)cell.x];
        // The middle of the cell: the place its inside flag is for (the middle of its left side is on the edge of a rectangle's first column; modified by ibis inc.).
        float2 from = float2(((float)cell.x + 0.5) / (float)grid, ((float)cell.y + 0.5) / (float)grid);
        bool inside = cell_data.z > 0.5;
        float d = 1e20;
        uint edge_count = (uint)cell_data.y;
        for (uint i = 0u; i < edge_count; i++) {
            uint k = (uint)shape_points[list0 + (uint)cell_data.x + i].x;
            float2 au = shape_points[points0 + k].xy;
            float2 bu = shape_points[points0 + k + 1u].xy;
            // Does the way from the cell's left side to the pixel cross this edge?
            float2 r = u - from;
            float2 s = bu - au;
            float o1 = r.x * (au.y - from.y) - r.y * (au.x - from.x);
            float o2 = r.x * (bu.y - from.y) - r.y * (bu.x - from.x);
            float o3 = s.x * (from.y - au.y) - s.y * (from.x - au.x);
            float o4 = s.x * (u.y - au.y) - s.y * (u.x - au.x);
            if ((o1 > 0.0) != (o2 > 0.0) && (o3 > 0.0) != (o4 > 0.0)) { inside = !inside; }
            float2 a = origin + au * size;
            float2 b = origin + bu * size;
            float2 e = b - a;
            float2 w = pixel - a;
            float2 q = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
            d = min(d, dot(q, q));
        }
        distance = (inside ? -1.0 : 1.0) * (edge_count > 0u ? sqrt(d) : 1.0e4);
    } else if ((sprite.flip & 4u) != 0u) {
        // Cut to the ellipse inscribed in the bounds: the distance to it, to the first order (f / |grad f| for f the ellipse's equation minus 1).
        float2 half_size = sprite.bounds.size * 0.5;
        float2 q = (pixel - (sprite.bounds.origin + half_size)) / half_size;
        float len = max(length(q), 1e-6);
        float2 grad = q / (len * half_size);
        distance = (len - 1.0) / max(length(grad), 1e-6);
    }

    float soft_alpha = 1.0;
    if (sprite.soft_sigma > 0.0) {
        // A soft edge: the opacity rises as the error function of the way inside the edge ((depth - shift) / sigma); a plain rectangle is the product of its two sides' rises
        // (the corner is that product), any other shape (the cut, the ellipse, rounded corners) the rise of the distance to its edge.
        bool plain = sprite.shape_count == 0u && (sprite.flip & 4u) == 0u && sprite.corner_radii.top_left == 0.0 && sprite.corner_radii.top_right == 0.0
            && sprite.corner_radii.bottom_left == 0.0 && sprite.corner_radii.bottom_right == 0.0;
        if (plain) {
            float2 half_size = sprite.bounds.size * 0.5;
            float2 depth = half_size - abs(pixel - (sprite.bounds.origin + half_size));
            soft_alpha = soft_phi((depth.x - sprite.soft_shift) / sprite.soft_sigma) * soft_phi((depth.y - sprite.soft_shift) / sprite.soft_sigma);
        } else {
            soft_alpha = soft_phi((-distance - sprite.soft_shift) / sprite.soft_sigma);
        }
    }

    float4 color = sample;
    if (sprite.grayscale != 0u) {
        float3 grayscale = dot(color.rgb, GRAYSCALE_FACTORS);
        color = float4(grayscale, sample.a);
    }
    color = apply_color_transform(sprite.color_kind, sprite.color_params, color);
    if (sprite.color_kind == 2u || sprite.color_kind == 5u) {
        color = transformed_bilinear(sprite, clamp(input.tile_position, tile_min, max(tile_min, tile_max)), atlas_size);
    }
    color.a *= sprite.opacity * saturate(0.5 - distance) * soft_alpha;
    return color;
}

/*
**
**              Textured quads (ibis: an offscreen texture drawn through a 4x4 transform)
**
*/

struct TexturedQuad {
    uint order;
    uint texture_id;
    float opacity;
    uint flags;
    // Multiplies the colors.
    float shade;
    float shade_pad0;
    float shade_pad1;
    float shade_pad2;
    // The rectangle on the plane z = 0, in device pixels.
    Bounds bounds;
    Bounds content_mask;
    // left, top, width, height of the part of the texture drawn, in 0..1.
    float4 uv;
    // The transform, column-major.
    float4 column0;
    float4 column1;
    float4 column2;
    float4 column3;
    Bounds screen_bounds;
};

struct TexturedQuadVertexOutput {
    nointerpolation uint quad_id: TEXCOORD0;
    float4 position: SV_Position;
    float2 texture_position: TEXCOORD1;
};

StructuredBuffer<TexturedQuad> textured_quads: register(t1);

// The homogeneous screen position (x, y, z, w) of a point of the rectangle's plane.
float4 textured_quad_clip(TexturedQuad quad, float2 plane_position) {
    return quad.column0 * plane_position.x + quad.column1 * plane_position.y + quad.column3;
}

TexturedQuadVertexOutput textured_quad_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint quad_id = batch_start_index + instance_id;
    TexturedQuad quad = textured_quads[quad_id];
    float2 origin = quad.bounds.origin;
    float2 extent = quad.bounds.size;
    float4 clip = textured_quad_clip(quad, origin + unit_vertex * extent);

    TexturedQuadVertexOutput output;
    // Pixels (x / w, y / w) to normalized device coordinates, kept homogeneous so that the hardware interpolates the
    // texture with perspective. The depth makes the hardware cut at w = 0.001 (the plane of the eye); no depth test.
    output.position = float4(
        clip.x * 2.0 / global_viewport_size.x - clip.w,
        clip.w - clip.y * 2.0 / global_viewport_size.y,
        clip.w - 0.001,
        clip.w);
    if ((quad.flags & 1u) != 0u) {
        // Cull the back face: the winding of the rectangle's corners on the screen.
        float4 c0 = textured_quad_clip(quad, origin);
        float4 c1 = textured_quad_clip(quad, origin + float2(extent.x, 0.0));
        float4 c2 = textured_quad_clip(quad, origin + float2(0.0, extent.y));
        if (c0.w > 0.001 && c1.w > 0.001 && c2.w > 0.001) {
            float2 p0 = c0.xy / c0.w;
            float2 p1 = c1.xy / c1.w;
            float2 p2 = c2.xy / c2.w;
            float area = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
            if (area < 0.0) {
                output.position = float4(2.0, 2.0, 2.0, 1.0);
            }
        }
    }
    output.quad_id = quad_id;
    output.texture_position = quad.uv.xy + unit_vertex * quad.uv.zw;
    return output;
}

float4 textured_quad_fragment(TexturedQuadVertexOutput input): SV_Target {
    TexturedQuad quad = textured_quads[input.quad_id];
    float2 pixel = input.position.xy;
    float2 mask_end = quad.content_mask.origin + quad.content_mask.size;
    if (pixel.x < quad.content_mask.origin.x || pixel.y < quad.content_mask.origin.y ||
        pixel.x >= mask_end.x || pixel.y >= mask_end.y) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    // The pass holds premultiplied colors.
    float4 color = t_sprite.SampleLevel(s_sprite, input.texture_position, 0.0);
    return float4(color.rgb * quad.shade, color.a) * quad.opacity;
}

/*
**
**              Textured meshes (ibis: an offscreen texture on a triangle mesh through a 4x4 transform)
**
*/

struct MeshVertex {
    float3 position;
    // The vertex's own shade (ibis #88): it multiplies the mesh's and is interpolated across the triangle.
    float vertex_shade;
    float2 uv;
    float2 pad1;
};

cbuffer MeshParams: register(b2) {
    float4 mesh_column0;
    float4 mesh_column1;
    float4 mesh_column2;
    float4 mesh_column3;
    // x, y, width, height
    float4 mesh_content_mask;
    float mesh_opacity;
    float mesh_shade;
    uint mesh_flags;
    uint mesh_pad;
};

StructuredBuffer<MeshVertex> mesh_vertices: register(t1);
StructuredBuffer<uint> mesh_indices: register(t2);

struct TexturedMeshVertexOutput {
    float4 position: SV_Position;
    float2 texture_position: TEXCOORD0;
    float vertex_shade: TEXCOORD1;
};

TexturedMeshVertexOutput textured_mesh_vertex(uint vertex_id: SV_VertexID) {
    MeshVertex v = mesh_vertices[mesh_indices[vertex_id]];
    float4 clip = mesh_column0 * v.position.x + mesh_column1 * v.position.y + mesh_column2 * v.position.z + mesh_column3;
    TexturedMeshVertexOutput output;
    output.position = float4(
        clip.x * 2.0 / global_viewport_size.x - clip.w,
        clip.w - clip.y * 2.0 / global_viewport_size.y,
        clip.w - 0.001,
        clip.w);
    output.texture_position = v.uv;
    output.vertex_shade = v.vertex_shade;
    return output;
}

float4 textured_mesh_fragment(TexturedMeshVertexOutput input): SV_Target {
    float2 pixel = input.position.xy;
    float2 mask_end = mesh_content_mask.xy + mesh_content_mask.zw;
    if (pixel.x < mesh_content_mask.x || pixel.y < mesh_content_mask.y || pixel.x >= mask_end.x || pixel.y >= mask_end.y) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float4 color = t_sprite.SampleLevel(s_sprite, input.texture_position, 0.0);
    return float4(color.rgb * mesh_shade * input.vertex_shade, color.a) * mesh_opacity;
}
