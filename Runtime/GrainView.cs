using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

namespace Loam
{
    /// <summary>
    /// Draws the grains of a <see cref="GranularSolver"/> — clods in flight, lying, going into the ground — as
    /// instances of one lumpy mesh (shader Loam/Grain), coloured by their material. Call <see cref="Show"/> once; the
    /// grains are drawn every frame after that (what the solver's last step left in <see cref="GranularSolver.Instances"/>).
    /// <para>A game with textures of its own draws the same instance data with its own meshes and shader.</para>
    /// </summary>
    [AddComponentMenu("Loam/Grain View")]
    public sealed class GrainView : MonoBehaviour
    {
        [Tooltip("The grains' material (shader Loam/Grain). None: one is made.")]
        public Material Material;
        [Tooltip("Show which grains are lumps (several grains' worth of ground in one piece): each in a colour of its own, single grains dimmed.")]
        public bool TintClumps;

        /// <summary>What coated grains (<see cref="GranularSolver.Coat"/>) are coated with: colour, and in alpha how much of the grain it hides.</summary>
        public Color CoatColour = new Color(0.62f, 0.62f, 0.6f, 0.9f);

        private static readonly int GrainsId = Shader.PropertyToID("_Grains"), ClumpsId = Shader.PropertyToID("_GrainClumps");
        private static readonly int TintId = Shader.PropertyToID("_LoamTintClumps");
        private static readonly int SkyId = Shader.PropertyToID("_LoamSky"), EquatorId = Shader.PropertyToID("_LoamEquator"), GroundId = Shader.PropertyToID("_LoamGround");

        private GranularSolver _solver;
        private GraphicsBuffer _grains, _clumps;
        private NativeArray<uint> _clumpIds;
        private Mesh _mesh;
        private bool _ownsMaterial;
        private MaterialPropertyBlock _block;

        /// <summary>Starts drawing a solver's grains, in the colours of this palette (its first eight materials).</summary>
        public void Show(GranularSolver solver, GroundPalette palette)
        {
            Hide();
            _solver = solver;
            _grains = new GraphicsBuffer(GraphicsBuffer.Target.Structured, solver.Capacity, 32);
            _clumps = new GraphicsBuffer(GraphicsBuffer.Target.Structured, solver.Capacity, 4);
            _clumpIds = new NativeArray<uint>(solver.Capacity, Allocator.Persistent);
            _mesh = Clod();
            _block = new MaterialPropertyBlock();
            if (Material == null)
            {
                Material = new Material(Resources.Load<Shader>("LoamGrain")) { name = "Loam Grain", hideFlags = HideFlags.DontSave };
                _ownsMaterial = true;
            }

            var colours = new Color[8];
            for (var i = 0; i < 8; i++) colours[i] = i < palette.Colors.Length ? (Color)palette.Colors[i] : Color.gray;
            Material.SetColorArray("_LoamColours", colours);
            Material.SetColor("_LoamCoatColour", CoatColour);
        }

        public void Hide()
        {
            _solver = null;
            _grains?.Release();
            _clumps?.Release();
            _grains = _clumps = null;
            if (_clumpIds.IsCreated) _clumpIds.Dispose();
            if (_mesh != null) Kill(_mesh);
            _mesh = null;
            if (_ownsMaterial && Material != null)
            {
                Kill(Material);
                Material = null;
                _ownsMaterial = false;
            }
        }

        private void OnDestroy() => Hide();

        private void LateUpdate() => Draw();

        /// <summary>Draws the grains for this frame (LateUpdate does it; a host with its own frame order may call it itself).</summary>
        public void Draw(Camera only = null)
        {
            if (_solver == null || _solver.Count == 0) return;
            if (_solver.Placed < _solver.Count) _solver.Place(_solver.Placed); // (grains added since the step: drawn from their first frame, as themselves)
            var count = _solver.Count;
            _grains.SetData(_solver.Instances, 0, 0, count);
            _block.SetBuffer(GrainsId, _grains);
            if (TintClumps)
            {
                var particles = _solver.Particles;
                for (var i = 0; i < count; i++) // (a lump's colour is its own: from what it is, not from where it is in the pool)
                    _clumpIds[i] = particles[i].Pieces >= 2 ? 1u + particles[i].Seed * 131u + particles[i].Pieces * 17u + particles[i].Units : 0u;
                _clumps.SetData(_clumpIds, 0, 0, count);
            }

            _block.SetBuffer(ClumpsId, _clumps);
            _block.SetFloat(TintId, TintClumps ? 1f : 0f);
            // The sky's light by hand: a procedural draw has no light probe of its own.
            Color sky, equator, ground;
            if (RenderSettings.ambientMode == AmbientMode.Trilight)
            {
                sky = RenderSettings.ambientSkyColor;
                equator = RenderSettings.ambientEquatorColor;
                ground = RenderSettings.ambientGroundColor;
            }
            else
            {
                sky = equator = ground = RenderSettings.ambientMode == AmbientMode.Flat ? RenderSettings.ambientLight : RenderSettings.ambientSkyColor;
            }

            _block.SetVector(SkyId, sky);
            _block.SetVector(EquatorId, equator);
            _block.SetVector(GroundId, ground);
            var parameters = new RenderParams(Material)
            {
                worldBounds = new Bounds(Vector3.zero, Vector3.one * 100000f), matProps = _block, shadowCastingMode = ShadowCastingMode.On,
                receiveShadows = true, camera = only,
            };
            Graphics.RenderMeshPrimitives(parameters, _mesh, 0, count);
        }

        /// <summary>A clod: a ball of 80 faces with every corner pushed in or out a little (the same every time), about 0.45 across its radius.</summary>
        private static Mesh Clod()
        {
            // An icosahedron, each face split in four.
            var t = (1f + Mathf.Sqrt(5f)) * 0.5f;
            var corners = new List<Vector3>
            {
                new Vector3(-1, t, 0), new Vector3(1, t, 0), new Vector3(-1, -t, 0), new Vector3(1, -t, 0),
                new Vector3(0, -1, t), new Vector3(0, 1, t), new Vector3(0, -1, -t), new Vector3(0, 1, -t),
                new Vector3(t, 0, -1), new Vector3(t, 0, 1), new Vector3(-t, 0, -1), new Vector3(-t, 0, 1),
            };
            var faces = new List<int>
            {
                0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
                3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
            };
            for (var i = 0; i < corners.Count; i++) corners[i] = corners[i].normalized;
            var middle = new Dictionary<long, int>();
            int Middle(int a, int b)
            {
                var key = a < b ? ((long)a << 32) | (uint)b : ((long)b << 32) | (uint)a;
                if (middle.TryGetValue(key, out var m)) return m;
                corners.Add(((corners[a] + corners[b]) * 0.5f).normalized);
                middle[key] = corners.Count - 1;
                return corners.Count - 1;
            }

            var split = new List<int>();
            for (var f = 0; f < faces.Count; f += 3)
            {
                int a = faces[f], b = faces[f + 1], c = faces[f + 2];
                int ab = Middle(a, b), bc = Middle(b, c), ca = Middle(c, a);
                split.AddRange(new[] { a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca });
            }

            for (var i = 0; i < corners.Count; i++)
            {
                var p = corners[i];
                var bump = Mathf.Sin(p.x * 7.3f + 1.7f) * Mathf.Sin(p.y * 5.9f + 0.4f) * Mathf.Sin(p.z * 6.7f + 2.9f);
                var ridge = Mathf.Sin(p.x * 3.1f + p.y * 2.3f - p.z * 2.7f);
                corners[i] = p * (0.45f * (1f + 0.22f * bump + 0.12f * ridge));
            }

            // Flat faces (every corner of a face its own vertex): broken ground has edges.
            var vertices = new Vector3[split.Count];
            var normals = new Vector3[split.Count];
            var triangles = new int[split.Count];
            for (var f = 0; f < split.Count; f += 3)
            {
                Vector3 a = corners[split[f]], b = corners[split[f + 1]], c = corners[split[f + 2]];
                var n = Vector3.Cross(b - a, c - a).normalized;
                for (var k = 0; k < 3; k++)
                {
                    vertices[f + k] = corners[split[f + k]];
                    normals[f + k] = Vector3.Slerp(n, corners[split[f + k]].normalized, 0.45f); // edges, but soft ones
                    triangles[f + k] = f + k;
                }
            }

            var mesh = new Mesh { name = "Loam Clod", hideFlags = HideFlags.DontSave };
            mesh.vertices = vertices;
            mesh.normals = normals;
            mesh.triangles = triangles;
            mesh.RecalculateBounds();
            return mesh;
        }

        private static void Kill(Object o)
        {
            if (Application.isPlaying) Destroy(o);
            else DestroyImmediate(o);
        }
    }
}
