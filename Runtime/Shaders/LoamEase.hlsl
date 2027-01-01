#ifndef LOAM_EASE_INCLUDED
#define LOAM_EASE_INCLUDED

// The ground on its way from what was drawn of it to what it is now: the twin of TerrainEase.cs, for a host's own shaders. Whatever is drawn on meshes of TerrainRefineJob goes this way, in
// every pass: the picture, its shadow, its depth, its normals, and water or decals laid over it. So do meshes of SurfaceNetsJob with a history, but for the shape before the relief: they have
// none, and nothing of it in their look (LoamEaseShape is not for them).
//
//   float4 easeFrom : TEXCOORD2; float4 easeLook : TEXCOORD3; …          // stream 1: TerrainEaseVertex (From, Look; in 4 and 5 the layers' weights)
//   float3 posWS = LoamEasedPositionWS(input.positionOS.xyz, input.easeFrom);
//   float back = LoamEaseStandsBack(input.normalOS);
//   o.positionCS = TransformWorldToHClip(LoamEaseStoodBack(posWS, back)); // (a shadow pass: posWS - lightDirectionWS * back)
//   o.normalWS = TransformObjectToWorldNormal(LoamEasedNormalOS(input.normalOS, input.easeLook, LoamEaseLookLeft(input.easeFrom)));
//
// Include it after URP's Core.hlsl. The clock is TerrainEase.Clock, set by the host once a frame: as the global _LoamNow, or one of its own: #define LOAM_EASE_CLOCK before.
#ifndef LOAM_EASE_CLOCK
float _LoamNow;
#define LOAM_EASE_CLOCK _LoamNow
#endif

#define LOAM_EASE_SECONDS 0.12 // = TerrainEase.Seconds
#define LOAM_EASE_LOOK_SECONDS 0.35 // = TerrainEase.LookSeconds
#define LOAM_EASE_GONE_SECONDS 0.6 // = TerrainEase.GoneSeconds
#define LOAM_EASE_CAME_SECONDS 0.2 // = TerrainEase.CameSeconds
#define LOAM_EASE_CLOCK_FROM 50.0 // under TerrainEase.ClockOffset: no real start time is this early

// TerrainEase.UnpackNormal
float3 LoamUnpackEaseNormal(float2 packed)
{
    float2 f = packed * 2.0 - 1.0;
    float3 n = float3(f.x, 1.0 - abs(f.x) - abs(f.y), f.y);
    float t = saturate(-n.y);
    n.x += n.x >= 0 ? -t : t;
    n.z += n.z >= 0 ? -t : t;
    return normalize(n);
}

// TerrainEase.LooseOf / ShapeOf: a look's first two numbers hold how loose and how bound the ground is and, over that, in twos, the
// normal of the shape before its relief.
float2 LoamEaseLoose(float4 look) { return look.xy - 2.0 * floor(look.xy * 0.5); }
float3 LoamEaseShape(float4 look) { return LoamUnpackEaseNormal(floor(look.xy * 0.5) / 1023.0); }

// Whether a vertex carries an ease at all (`from`: where it was drawn until its chunk was rebuilt, and when it left there). Its start time is on the ease clock, which begins at 100
// (TerrainEase.ClockOffset): a mesh without the stream reads 0 (or 1) there, and "arrived long ago" is far below zero.
// Without this a mesh with no ease, in a scene where nothing runs the clock, is drawn "from" the origin: all of it pulled into one point.
bool LoamEases(float4 from) { return from.w > LOAM_EASE_CLOCK_FROM; }

// A rebuilt chunk's vertex is drawn from where it was, closing the distance left by the same share every instant (TerrainEase.Drawn). The collider is at the new shape already. Every
// pass draws it there — the shadow and depth passes too, or the ground would shadow itself wherever its new shape lies above the one that is drawn.
// Worked out in the world's space, not the chunk's: two chunks each draw a copy of the vertices on the seam between
// them, from the same numbers (TerrainEaseHistory) — moved to the world first, both ends are the same in both chunks to
// the last bit, and so is the place between them. The seam is as tight on the way as it is at rest. (Eased in each
// chunk's own space the two copies came out a rounding apart, and now and then a pixel of the void showed between.)
float3 LoamEasedPositionWS(float3 toOS, float4 from)
{
    float3 toWS = TransformObjectToWorld(toOS);
    if (!LoamEases(from)) return toWS;
    float left = exp(-max(LOAM_EASE_CLOCK - from.w, 0.0) / LOAM_EASE_SECONDS);
    return lerp(toWS, TransformObjectToWorld(from.xyz), left);
}

// How far (m) a vertex stands back from whoever looks at it (a shadow pass: from its light). When a face comes or goes both are drawn for a moment, the ground as it was, on its way
// under the ground as it is now, and that; what belongs to one of them alone is out of sight in the first frame (it came) or in the last (it went), wherever the one runs straight and
// the other bends. The length of its normal says which, and since when on the ease clock: TerrainEase.StandsBack, Phase.
float LoamEaseStandsBack(float3 normalOS)
{
    float l = dot(normalOS, normalOS);
    if (l > 0.25 && l < 4.0) return 0.0;
    float phase = saturate(l > 1.0 ? (LOAM_EASE_CLOCK - sqrt(l)) / LOAM_EASE_GONE_SECONDS : 1.0 - (LOAM_EASE_CLOCK - rsqrt(max(l, 1e-20))) / LOAM_EASE_CAME_SECONDS);
    return phase * phase * phase / (1.01 - phase * phase);
}

// The place a camera draws it at.
float3 LoamEaseStoodBack(float3 posWS, float back) { return back > 0.0 ? posWS - GetWorldSpaceNormalizeViewDir(posWS) * back : posWS; }

// How much of its look's change is still to come: slower than the shape. A rebuild re-weighs how loose the ground is,
// the layers' mix and the lighting normal, and a colour that followed each rebuild at once flickered.
float LoamEaseLookLeft(float4 from) { return LoamEases(from) ? exp(-max(LOAM_EASE_CLOCK - from.w, 0.0) / LOAM_EASE_LOOK_SECONDS) : 0.0; }

// (At rest it is as the mesh has it: its length is the mark of a face that came or goes.)
float3 LoamEasedNormalOS(float3 normalOS, float4 look, float left)
{
    return left <= 0.001 ? normalOS : normalize(lerp(normalize(normalOS), LoamUnpackEaseNormal(look.zw), left));
}

#endif
