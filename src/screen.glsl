#version 330
uniform sampler2D plate;
uniform sampler2D artwork;
uniform mat3 pixelToScreen;
uniform float gain;
out vec4 fragColor;

void main() {
    // The first row of both textures and of the readback is the top image row.
    vec2 pixel = gl_FragCoord.xy - 0.5;
    vec3 p = pixelToScreen * vec3(pixel, 1.0);
    vec2 uv = p.xy / (abs(p.z) > 1e-8 ? p.z : 1e-8);
    vec2 edge = min(uv, 1.0 - uv);
    vec2 width = max(fwidth(uv), vec2(1e-7));
    vec2 coverage = clamp(edge / width + 0.5, 0.0, 1.0);
    vec3 glass = texelFetch(plate, ivec2(pixel), 0).rgb;
    vec3 ink = texture(artwork, uv).rgb;
    float mask = all(greaterThanEqual(edge, vec2(0.0))) ? coverage.x * coverage.y : 0.0;
    // Approximate display gamma. Add light to retain highlights on the blank glass.
    vec3 light = pow(glass, vec3(2.2)) + gain * mask * pow(ink, vec3(2.2));
    fragColor = vec4(pow(light, vec3(1.0 / 2.2)), 1.0);
}
