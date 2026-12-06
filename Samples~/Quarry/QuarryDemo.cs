using System.Collections.Generic;
using Loam;
using UnityEngine;

namespace Loam.Samples
{
    /// <summary>
    /// A hill of soil over clay over rock that you can dig and blast: left mouse button digs where you point, right
    /// mouse button sets off a blast; the soil left hanging slumps and slides to its angle of repose. Put this on an
    /// empty object in a URP scene with a directional light and a camera looking at it, and press Play.
    /// </summary>
    public sealed class QuarryDemo : MonoBehaviour
    {
        public const int SizeX = 72, SizeY = 44, SizeZ = 72;
        public const float Cell = 0.5f;
        public const byte Soil = 0, Clay = 1, Rock = 2, Bedrock = 3;

        private VoxelGrid _grid;
        private GroundPalette _palette;
        private GroundView _view;
        private SoilSimulation _soil;
        private float _soilTimer;

        public static GroundPalette Palette() => new GroundPalette(new[]
        {
            new GroundMaterial { Name = "Soil", Hardness = 1, Color = new Color32(104, 86, 58, 255), Granular = true, ReposeAngle = 34f, CohesionHeight = 1 },
            new GroundMaterial { Name = "Clay", Hardness = 2, Color = new Color32(150, 98, 66, 255), Granular = true, ReposeAngle = 48f, CohesionHeight = 3 },
            new GroundMaterial { Name = "Rock", Hardness = 3, Color = new Color32(122, 122, 126, 255) },
            GroundMaterial.Bedrock(new Color32(52, 52, 58, 255)),
        });

        /// <summary>The untouched surface's height at a column, in cells.</summary>
        public static float Surface(int x, int z)
        {
            var hill = Mathf.Exp(-((x - 36f) * (x - 36f) + (z - 36f) * (z - 36f)) / 420f);
            return 18f + 14f * hill + (Mathf.PerlinNoise(x * 0.09f + 2.3f, z * 0.09f + 5.1f) - 0.5f) * 3f;
        }

        /// <summary>The hill: soil on top, clay under it, rock below, bedrock at the bottom.</summary>
        public static VoxelGrid Build()
        {
            var g = new VoxelGrid(SizeX, SizeY, SizeZ, Cell);
            for (var z = 0; z < SizeZ; z++)
            for (var x = 0; x < SizeX; x++)
            {
                var h = Surface(x, z);
                g.Surface[z * SizeX + x] = h;
                for (var y = 0; y < SizeY; y++)
                {
                    var i = g.Index(x, y, z);
                    g.Density[i] = VoxelGrid.SurfaceDensity(h, y);
                    var depth = h - y;
                    g.Material[i] = y < 2 ? Bedrock : depth < 3f ? Soil : depth < 9f ? Clay : Rock;
                }
            }

            return g;
        }

        /// <summary>Digs a ball out of the ground (a tool that breaks soil and clay, not rock).</summary>
        public static DigResult Dig(VoxelGrid g, GroundPalette palette, Vector3 at, float radius) =>
            VoxelEditor.DigSphere(g, at / Cell, radius / Cell, 1f, 2, palette.Hardness);

        /// <summary>A blast: breaks everything but bedrock within its radius.</summary>
        public static DigResult Blast(VoxelGrid g, GroundPalette palette, Vector3 at, float radius) =>
            VoxelEditor.Blast(g, at / Cell, radius / Cell, 3, Vector3.zero, 0f, palette.Hardness);

        /// <summary>One step of the soil: what hangs slumps, what is too steep slides. Returns whether anything moved.</summary>
        public static bool Settle(SoilSimulation soil, GroundView view, float time)
        {
            if (soil.ActiveCount == 0) return false;
            soil.Step(time);
            var changed = soil.Changed;
            for (var k = 0; k < changed.Length; k++) view.MarkDirty(changed[k]);
            return changed.Length > 0;
        }

        private void Start()
        {
            _palette = Palette();
            _grid = Build();
            _soil = new SoilSimulation(_grid, _palette);
            _view = gameObject.AddComponent<GroundView>();
            _view.Show(_grid, _palette);
        }

        private void Update()
        {
            _soilTimer += Time.deltaTime;
            if (_soilTimer < 0.05f) return;
            _soilTimer = 0f;
            Settle(_soil, _view, Time.time);
        }

        private void OnGUI()
        {
            GUILayout.BeginArea(new Rect(12, 12, 330, 64), GUI.skin.box);
            GUILayout.Label("Left mouse button: dig.  Right mouse button: blast.");
            GUILayout.Label($"Soil cells moving: {(_soil != null ? _soil.ActiveCount : 0)}");
            GUILayout.EndArea();
            var e = Event.current;
            if (e.type != EventType.MouseDown || Camera.main == null) return;
            var ray = Camera.main.ScreenPointToRay(new Vector3(e.mousePosition.x, Screen.height - e.mousePosition.y, 0f));
            if (!Physics.Raycast(ray, out var hit, 500f)) return;
            var at = hit.point - transform.position;
            var result = e.button == 0 ? Dig(_grid, _palette, at - hit.normal * 0.3f, 1.3f) : Blast(_grid, _palette, at - hit.normal * 0.8f, 3f);
            if (!result.Changed) return;
            _view.MarkDirty(result.Min, result.Max);
            _soil.ActivateRegion(result.Min - Vector3Int.one * 2, result.Max + Vector3Int.one * 2);
        }

        private void OnDestroy()
        {
            if (_view != null) _view.Hide();
            _soil?.Dispose();
            _grid?.Dispose();
        }
    }
}
