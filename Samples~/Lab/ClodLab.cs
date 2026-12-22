using System.Collections.Generic;
using Loam;
using UnityEngine;

namespace Loam.Samples
{
    /// <summary>
    /// One patch of live ground with its two views: a hill of soil over clay over rock with a buried hollow in it,
    /// run by <see cref="LiveGround"/>, drawn by <see cref="GroundView"/> and <see cref="GrainView"/>.
    /// </summary>
    public sealed class LabWorld
    {
        public const int SizeX = 64, SizeY = 44, SizeZ = 64;
        public const float Cell = 0.5f;
        public const byte Soil = 0, Clay = 1, Rock = 2, Bedrock = 3;

        public readonly LiveGround Ground;
        public readonly GameObject Root;
        public readonly GroundView View;
        public readonly GrainView Grains;

        public static GroundPalette Palette() => new GroundPalette(new[]
        {
            new GroundMaterial { Name = "Soil", Hardness = 1, Color = new Color32(112, 90, 60, 255), Granular = true, ReposeAngle = 34f, CohesionHeight = 1, Relief = GroundRelief.Soil },
            new GroundMaterial { Name = "Clay", Hardness = 2, Color = new Color32(150, 98, 66, 255), Granular = true, ReposeAngle = 48f, CohesionHeight = 3, Relief = GroundRelief.Clay },
            new GroundMaterial { Name = "Rock", Hardness = 3, Color = new Color32(122, 122, 126, 255), Relief = GroundRelief.Rock },
            GroundMaterial.Bedrock(new Color32(52, 52, 58, 255)),
        });

        /// <summary>The untouched surface's height at a column, in cells: a broad hill with a terrace cut into its side.</summary>
        public static float Surface(int x, int z)
        {
            var hill = Mathf.Exp(-((x - 32f) * (x - 32f) + (z - 34f) * (z - 34f)) / 380f);
            return 16f + 13f * hill + (Mathf.PerlinNoise(x * 0.09f + 2.3f, z * 0.09f + 5.1f) - 0.5f) * 2.5f;
        }

        /// <summary>The middle of the buried hollow (cells) and its radius: a cavity under the hill's side that nothing has ever touched.</summary>
        public static readonly Vector3 Hollow = new Vector3(44f, 17f, 30f);
        public const float HollowRadius = 3.2f;

        /// <param name="fineness">How fine dug ground is drawn (<see cref="GroundView.Fineness"/>; 1 as it is touched).</param>
        public LabWorld(Vector3 origin, string name, int grains = 16384, int fineness = 4)
        {
            var grid = new VoxelGrid(SizeX, SizeY, SizeZ, Cell);
            for (var z = 0; z < SizeZ; z++)
            for (var x = 0; x < SizeX; x++)
            {
                var h = Surface(x, z);
                grid.Surface[z * SizeX + x] = h;
                for (var y = 0; y < SizeY; y++)
                {
                    var i = grid.Index(x, y, z);
                    var depth = h - y;
                    grid.Material[i] = y < 2 ? Bedrock : depth < 3f ? Soil : depth < 10f ? Clay : Rock;
                    // The hollow: smooth walls, like a pocket washed out long ago.
                    var inside = HollowRadius - Vector3.Distance(new Vector3(x, y, z), Hollow);
                    var density = (int)VoxelGrid.SurfaceDensity(h, y);
                    if (inside > -2f) density = Mathf.Min(density, Mathf.Clamp(Mathf.RoundToInt(VoxelGrid.Iso - inside * VoxelGrid.SurfaceSharpness), 0, 255));
                    grid.Density[i] = (byte)density;
                }
            }

            var palette = Palette();
            Ground = new LiveGround(grid, palette, grains) { Origin = origin };
            Root = new GameObject(name);
            Root.transform.position = origin;
            View = Root.AddComponent<GroundView>();
            View.Fineness = fineness;
            View.Show(grid, palette);
            Grains = Root.AddComponent<GrainView>();
            Grains.Show(Ground.Grains, palette);
            Ground.Changed += View.MarkDirty;
        }

        /// <summary>World height of the untouched ground over a point of this world.</summary>
        public float Top(float x, float z) => Ground.Origin.y + Surface(Mathf.RoundToInt(x / Cell), Mathf.RoundToInt(z / Cell)) * Cell;

        /// <summary>A point on this world's ground (x and z in metres from its corner).</summary>
        public Vector3 On(float x, float z, float above = 0f) => new Vector3(Ground.Origin.x + x, Top(x, z) + above, Ground.Origin.z + z);

        public void Dispose()
        {
            if (Grains != null) Grains.Hide();
            if (View != null) View.Hide();
            Ground.Grid.Dispose();
            Ground.Dispose();
            if (Application.isPlaying) Object.Destroy(Root);
            else Object.DestroyImmediate(Root);
        }
    }

    /// <summary>
    /// The framework's lab: live ground to try things on, with no game round it. Put this on an empty object in a URP
    /// scene with a directional light and a camera looking at it, and press Play.
    /// <list type="bullet">
    /// <item>Left mouse button digs, right mouse button blasts. "Lumps" switches the bigger pieces of thrown ground —
    /// each one piece until it lands and breaks — on and off; "Show lumps" paints every lump its own colour.</item>
    /// <item>"Save" takes the whole ground — grid, soil, grains in flight — as bytes; "Load" puts it back and it goes on
    /// from that moment. "Load the old way" does what hosts did before: it has no grains and wakes every cell — and
    /// ground that held only because nothing had touched it (the buried hollow's roof) comes down.</item>
    /// </list>
    /// </summary>
    public sealed class ClodLab : MonoBehaviour
    {
        public bool Clumps = true;
        public bool ShowClumps;

        private LabWorld _world;
        private byte[] _saved, _savedOldWay;

        public LabWorld World => _world;

        private void Start()
        {
            _world = new LabWorld(transform.position, "Lab ground");
        }

        private void Update()
        {
            _world.Ground.Grains.Clumps = Clumps ? ClumpSettings.Natural : ClumpSettings.None;
            _world.Grains.TintClumps = ShowClumps;
            _world.Ground.Step(Time.deltaTime);
        }

        /// <summary>The whole ground as it is this moment.</summary>
        public void Save() => _saved = _world.Ground.Capture();

        public bool Load() => _saved != null && _world.Ground.Restore(_saved);

        /// <summary>
        /// What a host did before the ground could be saved whole: land every grain in the grid first, keep the grid
        /// alone, and after loading wake all of it.
        /// </summary>
        public void SaveOldWay()
        {
            OldWay.Flush(_world.Ground);
            _savedOldWay = _world.Ground.Capture();
        }

        public bool LoadOldWay()
        {
            if (_savedOldWay == null || !_world.Ground.Restore(_savedOldWay)) return false;
            OldWay.WakeEverything(_world.Ground);
            return true;
        }

        private void OnGUI()
        {
            var ground = _world.Ground;
            GUILayout.BeginArea(new Rect(12, 12, 300, 250), GUI.skin.box);
            GUILayout.Label("Left mouse button: dig.  Right: blast.");
            Clumps = GUILayout.Toggle(Clumps, " Lumps: bigger pieces that break up as they land");
            ShowClumps = GUILayout.Toggle(ShowClumps, " Show lumps (each in its own colour)");
            GUILayout.Label($"Grains {ground.Grains.Count}, of them lumps: {ground.Grains.ClumpCount} ({ground.Grains.ClumpedGrains} grains' worth)");
            GUILayout.Label($"Soil cells awake {ground.Soil.ActiveCount}, moved {ground.MovedCells}");
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Save")) Save();
            if (GUILayout.Button("Load")) Load();
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Save the old way")) SaveOldWay();
            if (GUILayout.Button("Load the old way")) LoadOldWay();
            GUILayout.EndHorizontal();
            if (GUILayout.Button("Clear the counters")) ground.MovedCells = ground.EmittedUnits = ground.Impacts = 0;
            GUILayout.EndArea();

            var e = Event.current;
            if (e.type != EventType.MouseDown || Camera.main == null || e.mousePosition.x < 320f && e.mousePosition.y < 270f) return;
            var ray = Camera.main.ScreenPointToRay(new Vector3(e.mousePosition.x, Screen.height - e.mousePosition.y, 0f));
            if (!Physics.Raycast(ray, out var hit, 500f)) return;
            if (e.button == 0) ground.Dig(hit.point - hit.normal * 0.3f, 1.3f, 2);
            else ground.Blast(hit.point - hit.normal * 0.9f, 3f, 3);
        }

        private void OnDestroy() => _world?.Dispose();
    }

    /// <summary>The way ground was saved and loaded before <see cref="LiveGround.Capture"/>: kept here to show what it did.</summary>
    public static class OldWay
    {
        /// <summary>Lands every grain in the grid at once, straight down, wherever it was (a save had to: grains could not be kept).</summary>
        public static void Flush(LiveGround ground)
        {
            ground.Grains.AbsorbAll();
            var touched = new List<int>();
            var deposits = ground.Grains.Deposits;
            for (var k = 0; k < deposits.Length; k++)
            {
                touched.Clear();
                VoxelEditor.Deposit(ground.Grid, ground.Palette.Granular, deposits[k].Cell, deposits[k].Material, deposits[k].Units, touched);
                foreach (var i in touched) ground.Soil.Activate(i);
            }
        }

        /// <summary>Wakes every cell of the grid (a load had to: nothing said which cells had been moving).</summary>
        public static void WakeEverything(LiveGround ground)
        {
            var grid = ground.Grid;
            ground.Soil.ActivateRegion(Vector3Int.zero, new Vector3Int(grid.SizeX - 1, grid.SizeY - 1, grid.SizeZ - 1));
        }
    }
}
