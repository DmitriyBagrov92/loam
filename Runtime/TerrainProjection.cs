using UnityEngine;

namespace Loam
{
    /// <summary>
    /// How the terrain shader lays its photo textures on a face, mirrored in C# so it can be measured and tested
    /// (a host's terrain shader does the same in HLSL: the projection normal, its biplanar mapping). Keep the two in step.
    /// </summary>
    public static class TerrainProjection
    {
        /// <summary>
        /// The normal that picks the projection axes: the real face (on the smooth normal's side). Vertex normals come from
        /// the density gradient and can lean 20°+ away from the triangle they shade (fresh cuts, thin ridges); choosing the
        /// projection by them smears the texture along the face.
        /// </summary>
        public static Vector3 Normal(Vector3 face, Vector3 smooth) => Vector3.Dot(face, smooth) < 0f ? -face : face;

        /// <summary>
        /// The same for a mesh that carries its shape's normal (<see cref="TerrainRefineJob"/>: the vertex colour's g, b):
        /// the smooth shape picks the projection, so a stone is not cut off along a triangle's edge; where the face stands
        /// well off the shape (cos below <see cref="ShapeAbove"/> … <see cref="FaceBelow"/>), the face does.
        /// </summary>
        public static Vector3 ShapeNormal(Vector3 face, Vector3 shape)
        {
            var f = Normal(face, shape).normalized;
            var s = shape.normalized;
            var t = Mathf.Clamp01((Vector3.Dot(f, s) - FaceBelow) / (ShapeAbove - FaceBelow));
            return Vector3.Lerp(f, s, t * t * (3f - 2f * t)).normalized;
        }

        /// <summary>cos of the angle face – shape: below the first the face picks the projection, above the second the shape.</summary>
        public const float FaceBelow = 0.9f, ShapeAbove = 0.97f;

        /// <summary>
        /// How much the texture is stretched on a face with normal <paramref name="face"/> when the projection is picked by
        /// <paramref name="projection"/>: 1 = true scale; a top-down photo on a wall goes to infinity. Biplanar mapping
        /// cannot do better than √3 ≈ 1.73 (a face square to none of the axes).
        /// </summary>
        public static float Stretch(Vector3 face, Vector3 projection)
        {
            var a = new Vector3(Mathf.Abs(projection.x), Mathf.Abs(projection.y), Mathf.Abs(projection.z));
            var ma = a.x > a.y && a.x > a.z ? 0 : a.y > a.z ? 1 : 2;
            var mi = a.x < a.y && a.x < a.z ? 0 : a.y < a.z ? 1 : 2;
            if (mi == ma) mi = ma == 2 ? 0 : ma + 1;
            var me = 3 - mi - ma;
            const float corner = 0.5773f;
            var w0 = Mathf.Clamp01((a[ma] - corner) / (1f - corner));
            var w1 = Mathf.Clamp01((a[me] - corner) / (1f - corner));
            w0 *= w0;
            w1 *= w1;
            var sum = Mathf.Max(w0 + w1, 1e-4f);
            w0 /= sum;
            w1 /= sum;
            if (w1 < 0.02f)
            {
                w1 = 0f;
                w0 = 1f;
            }

            return w0 / Mathf.Max(0.02f, Mathf.Abs(face[ma])) + w1 / Mathf.Max(0.02f, Mathf.Abs(face[me]));
        }
    }
}
