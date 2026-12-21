// =====================================================================================
//  Makers - YOLOv9 Object Detection  |  WinUI 3 (ONNX) GPU
//  ALL application logic lives in this one file (App.xaml.cs is only the tiny launcher).
//  Design lives in App.xaml + MainWindow.xaml.
// =====================================================================================
using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using OpenCvSharp;
using Windows.Storage;
using Windows.Storage.Pickers;
using WinRT.Interop;

namespace gui_detection_onnx_gpu_video_winui3
{
    public readonly record struct Det(float X1, float Y1, float X2, float Y2, float Score, int Cls);

    public sealed class DetItem
    {
        public string Text { get; set; } = "";
        public Brush Brush { get; set; } = null!;
    }

    // ------------------------------------------------------------------ Main window
    public sealed partial class MainWindow : Microsoft.UI.Xaml.Window
    {
        private const string AppTitle = "Makers - YOLOv9 Object Detection WinUI 3 (ONNX) GPU";
        private const string DefaultModel = "v9-s_mit.onnx";
        private static readonly string[] ImageExts = { ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff" };
        private static readonly string[] ModeNames = { "Image", "Webcam", "Video", "Folder" };

        private static readonly string[] Classes =
        {
            "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
            "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
            "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
            "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
            "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
            "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
            "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
            "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
            "hair drier","toothbrush"
        };

        // ---- model state
        private InferenceSession? _session;
        private string _inName = "images";
        private int _inW = 640, _inH = 480;
        private string _modelName = "–", _provider = "–";
        private volatile float _conf = 0.30f;
        private volatile float _iou = 0.40f;

        // ---- ui state
        private readonly IntPtr _hwnd;
        private bool _ready;
        private int _mode;                                   // 0 image, 1 webcam, 2 video, 3 folder
        private int _busy;
        private readonly Mat?[] _current = new Mat?[4];      // last rendered (annotated) frame per mode
        private WriteableBitmap? _wb;
        private byte[] _pix = Array.Empty<byte>();
        private readonly ObservableCollection<DetItem> _detItems = new();
        private List<string> _detKeys = new();
        private readonly DispatcherQueueTimer _debounce;

        // ---- sources
        private Mat? _imageSrc;
        private string _imageName = "";
        private string[] _folderFiles = Array.Empty<string>();
        private string[] _folderSel = Array.Empty<string>();
        private string _folderPath = "";
        private readonly Random _rng = new();
        private List<int> _cams = new();
        private int _camPos;
        private string? _videoPath;

        // ---- streaming (webcam / video)
        private CancellationTokenSource? _cts;
        private Task? _streamTask;
        private readonly ManualResetEventSlim _gate = new(true);
        private bool _streaming, _paused;
        private int _uiPending;

        public MainWindow()
        {
            InitializeComponent();
            Title = AppTitle;
            ExtendsContentIntoTitleBar = true;
            SetTitleBar(AppTitleBar);
            SystemBackdrop = new MicaBackdrop();
            _hwnd = WindowNative.GetWindowHandle(this);
            Maximize();

            DetList.ItemsSource = _detItems;
            _debounce = DispatcherQueue.CreateTimer();
            _debounce.Interval = TimeSpan.FromMilliseconds(250);
            _debounce.IsRepeating = false;
            _debounce.Tick += Debounce_Tick;

            Closed += (_, _) =>
            {
                _cts?.Cancel(); _gate.Set();
                _session?.Dispose();
                foreach (var m in _current) m?.Dispose();
                _imageSrc?.Dispose();
            };
            RootGrid.Loaded += RootGrid_Loaded;
            if (DisplayImage.Parent is FrameworkElement displayHost)
                displayHost.SizeChanged += (_, _) => { if (_ready && _current[_mode] is Mat cm) Render(cm); };
        }

        private void Maximize()
        {
            if (AppWindow.Presenter is OverlappedPresenter p) p.Maximize();
        }

        private async void RootGrid_Loaded(object sender, RoutedEventArgs e)
        {
            Maximize();
            _ready = true;
            ApplyMode();
            await RescanCamerasAsync();
            string def = Path.Combine(AppContext.BaseDirectory, DefaultModel);
            if (File.Exists(def)) await LoadModelAsync(def);
            else SetStatus("Ready — click “Load model (ONNX)” to begin.");
        }

        // =============================================================== Navigation / mode
        private async void Nav_SelectionChanged(NavigationView sender, NavigationViewSelectionChangedEventArgs args)
        {
            if (!_ready) return;
            if (args.SelectedItemContainer?.Tag is string t && int.TryParse(t, out int m) && m != _mode)
            {
                await StopStreamAsync();
                _mode = m;
                ApplyMode();
            }
        }

        private void ApplyMode()
        {
            ImageBar.Visibility = _mode == 0 ? Visibility.Visible : Visibility.Collapsed;
            WebcamBar.Visibility = _mode == 1 ? Visibility.Visible : Visibility.Collapsed;
            VideoBar.Visibility = _mode == 2 ? Visibility.Visible : Visibility.Collapsed;
            FolderBar.Visibility = _mode == 3 ? Visibility.Visible : Visibility.Collapsed;

            (string glyph, string title, string hint, string desc) = _mode switch
            {
                0 => ("\uE91B", "Open an image to detect objects", "Inference runs automatically right after you pick a file.", "Image inference — detect objects in a single picture."),
                1 => ("\uE722", "Start your webcam", "Use “Swap Cam” for multiple cameras and “Rescan” if one is missing.", "Webcam inference — live detection with FPS overlay."),
                2 => ("\uE714", "Select a video file", "MP4, AVI, MOV, MKV, WMV — plays with live FPS overlay.", "Video inference — frame-by-frame detection on a video file."),
                _ => ("\uE8B7", "Load a folder of images", "4 random images are analysed and shown as a 2 × 2 grid. Use Shuffle for another set.", "Folder inference — preview of 4 random images in a 2 × 2 grid."),
            };
            PlaceholderIcon.Glyph = glyph;
            PlaceholderTitle.Text = title;
            PlaceholderHint.Text = hint;
            ModeHint.Text = desc;
            StatusModeText.Text = $"Mode: {ModeNames[_mode]}";

            if (_current[_mode] is Mat m) { Render(m); SetResolution(m); }
            else { DisplayImage.Source = null; _wb = null; SetResolution(null); }
            ClearDetections();
            UpdateSourceText();
            UpdateUi();
            SetStatus($"{ModeNames[_mode]} mode");
        }

        private void UpdateUi()
        {
            bool busy = _busy > 0;
            Mat? cur = _current[_mode];

            LoadModelBtn.IsEnabled = !busy;
            // image
            LoadImageBtn.IsEnabled = !busy;
            SaveImageBtn.IsEnabled = !busy && _current[0] != null;
            ClearImageBtn.IsEnabled = !busy && (_current[0] != null || _imageSrc != null);
            // webcam
            StartCamBtn.IsEnabled = !busy && !_streaming;
            StopCamBtn.IsEnabled = _streaming && _mode == 1;
            SwapCamBtn.IsEnabled = !busy && _cams.Count > 1;
            CaptureBtn.IsEnabled = _current[1] != null;
            RescanBtn.IsEnabled = !busy;
            ClearCamBtn.IsEnabled = _current[1] != null || _streaming;
            // video
            SelectVideoBtn.IsEnabled = !busy;
            PlayPauseBtn.IsEnabled = !busy && _videoPath != null;
            bool playing = _streaming && _mode == 2 && !_paused;
            PlayPauseBtn.Icon = playing ? Ico("\uE769", "#FFC83D") : Ico("\uE768", "#6CCB5F");
            PlayPauseBtn.Label = playing ? "Pause" : "Play";
            StopVideoBtn.IsEnabled = _streaming && _mode == 2;
            ClearVideoBtn.IsEnabled = _current[2] != null || _videoPath != null;
            // folder
            LoadFolderBtn.IsEnabled = !busy;
            ShuffleBtn.IsEnabled = !busy && _folderFiles.Length > 0;
            SaveFolderBtn.IsEnabled = !busy && _current[3] != null;
            ClearFolderBtn.IsEnabled = !busy && (_current[3] != null || _folderFiles.Length > 0);

            BusyRing.IsActive = busy;
            Placeholder.Visibility = cur == null && !busy ? Visibility.Visible : Visibility.Collapsed;
            FpsOverlay.Visibility = _streaming && (_mode == 1 || _mode == 2) ? Visibility.Visible : Visibility.Collapsed;
            VideoProgress.Visibility = _mode == 2 && _current[2] != null ? Visibility.Visible : Visibility.Collapsed;

            // colored icons don't gray out by themselves -> dim them when the button is disabled
            foreach (var b in new[] { LoadImageBtn, SaveImageBtn, ClearImageBtn, StartCamBtn, StopCamBtn, SwapCamBtn, CaptureBtn,
                                      RescanBtn, ClearCamBtn, SelectVideoBtn, PlayPauseBtn, StopVideoBtn, ClearVideoBtn,
                                      LoadFolderBtn, ShuffleBtn, SaveFolderBtn, ClearFolderBtn })
                if (b.Icon is FontIcon fi) fi.Opacity = b.IsEnabled ? 1.0 : 0.3;
        }

        private static Windows.UI.Color Hex(string h)
        {
            h = h.TrimStart('#');
            if (h.Length == 6) h = "FF" + h;
            return Windows.UI.Color.FromArgb(Convert.ToByte(h.Substring(0, 2), 16), Convert.ToByte(h.Substring(2, 2), 16),
                                             Convert.ToByte(h.Substring(4, 2), 16), Convert.ToByte(h.Substring(6, 2), 16));
        }

        private static FontIcon Ico(string glyph, string hex)
            => new FontIcon { Glyph = glyph, Foreground = new SolidColorBrush(Hex(hex)) };

        private void ClearDetections()
        {
            _detItems.Clear(); _detKeys = new List<string>();
            DetCountText.Text = "0"; InferTimeText.Text = "–";
        }

        private void UpdateSourceText()
        {
            SourceText.Text = _mode switch
            {
                0 => string.IsNullOrEmpty(_imageName) ? "–" : _imageName,
                1 => _cams.Count == 0 ? "No camera" : $"Cam {_camPos + 1}/{_cams.Count} (#{_cams[_camPos]})",
                2 => _videoPath == null ? "–" : Path.GetFileName(_videoPath),
                _ => _folderFiles.Length == 0 ? "–" : $"{_folderFiles.Length} images",
            };
        }

        private void SetStatus(string s) => StatusText.Text = s;
        private void BeginBusy(string msg) { _busy++; SetStatus(msg); UpdateUi(); }
        private void EndBusy() { _busy = Math.Max(0, _busy - 1); UpdateUi(); }

        private void SetResolution(Mat? m) => ResolutionText.Text = m == null ? "–" : $"{m.Width} × {m.Height}";

        private async void ShowMessage(string title, string msg)
        {
            var dlg = new ContentDialog { Title = title, Content = msg, CloseButtonText = "OK", XamlRoot = RootGrid.XamlRoot };
            try { await dlg.ShowAsync(); } catch { /* another dialog already open */ }
        }

        private bool RequireModel()
        {
            if (_session != null) return true;
            ShowMessage("No model loaded", "Please click “Load model (ONNX)” and choose a YOLOv9 .onnx file first.");
            return false;
        }

        // =============================================================== Model
        private async void LoadModel_Click(object sender, RoutedEventArgs e)
        {
            var f = await PickFileAsync(".onnx");
            if (f != null) await LoadModelAsync(f.Path);
        }

        private async Task LoadModelAsync(string path)
        {
            await StopStreamAsync();
            BeginBusy($"Loading model {Path.GetFileName(path)} …");
            try
            {
                var (sess, ep) = await Task.Run(() => CreateSession(path));
                var meta = sess.InputMetadata.First();
                var dims = meta.Value.Dimensions;
                _inName = meta.Key;
                _inH = dims.Length == 4 && dims[2] > 0 ? dims[2] : 480;
                _inW = dims.Length == 4 && dims[3] > 0 ? dims[3] : 640;
                var old = _session;
                _session = sess;
                old?.Dispose();
                _modelName = Path.GetFileName(path);
                _provider = ep;

                ModelNameText.Text = _modelName;
                ModelInfoText.Text = $"Input: {_inW} × {_inH}  ·  name: {_inName}";
                ProviderText.Text = $"Provider: {ep}";
                ProviderText.Foreground = new SolidColorBrush(Hex(ep.StartsWith("CUDA") ? "#6CCB5F" : "#FFC83D"));
                StatusProviderText.Text = $"ONNX Runtime · {ep}";
                SetStatus($"Model loaded — {_modelName} on {ep}");
            }
            catch (Exception ex)
            {
                ShowMessage("Failed to load model", ex.Message);
                SetStatus("Model load failed");
            }
            finally { EndBusy(); }

            if (_session != null)
            {
                if (_mode == 0 && _imageSrc != null) await RunImageAsync();
                else if (_mode == 3 && _folderSel.Length > 0) await RunFolderAsync(false);
            }
        }

        private static (InferenceSession, string) CreateSession(string path)
        {
            try
            {
                using var opt = new SessionOptions();
                opt.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
                opt.AppendExecutionProvider_CUDA(0);
                return (new InferenceSession(path, opt), "CUDA (GPU)");
            }
            catch
            {
                using var opt = new SessionOptions();
                opt.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
                return (new InferenceSession(path, opt), "CPU");
            }
        }

        // =============================================================== Sliders
        private void ConfSlider_ValueChanged(object sender, RangeBaseValueChangedEventArgs e)
        {
            _conf = (float)e.NewValue;
            if (!_ready) return;
            ConfValueText.Text = _conf.ToString("0.00");
            _debounce.Stop(); _debounce.Start();
        }

        private void IouSlider_ValueChanged(object sender, RangeBaseValueChangedEventArgs e)
        {
            _iou = (float)e.NewValue;
            if (!_ready) return;
            IouValueText.Text = _iou.ToString("0.00");
            _debounce.Stop(); _debounce.Start();
        }

        private async void Debounce_Tick(DispatcherQueueTimer sender, object args)
        {
            if (_busy > 0) { sender.Start(); return; }       // retry shortly
            if (_mode == 0 && _imageSrc != null) await RunImageAsync();
            else if (_mode == 3 && _folderSel.Length > 0) await RunFolderAsync(false);
            // webcam / video read the sliders live every frame
        }

        // =============================================================== IMAGE mode
        private async void LoadImage_Click(object sender, RoutedEventArgs e)
        {
            if (!RequireModel()) return;
            var f = await PickFileAsync(ImageExts);
            if (f == null) return;
            try
            {
                byte[] bytes = await File.ReadAllBytesAsync(f.Path);
                var mat = Cv2.ImDecode(bytes, ImreadModes.Color);
                if (mat.Empty()) throw new InvalidDataException("Unsupported or corrupt image.");
                _imageSrc?.Dispose();
                _imageSrc = mat;
                _imageName = f.Name;
                UpdateSourceText();
                await RunImageAsync();                       // immediate inference
            }
            catch (Exception ex) { ShowMessage("Cannot open image", ex.Message); }
        }

        private async Task RunImageAsync()
        {
            if (_imageSrc == null || !RequireModel()) return;
            BeginBusy("Running inference …");
            try
            {
                var src = _imageSrc.Clone();
                float c = _conf, i = _iou;
                var (mat, dets, ms) = await Task.Run(() =>
                {
                    var sw = Stopwatch.StartNew();
                    var d = Detect(src, c, i);
                    Draw(src, d);
                    sw.Stop();
                    return (src, d, sw.Elapsed.TotalMilliseconds);
                });
                ShowMat(mat, 0);
                UpdateDetections(dets, ms);
                SetResolution(mat);
                SetStatus($"{_imageName} — {dets.Count} object(s) in {ms:F0} ms");
            }
            catch (Exception ex) { ShowMessage("Inference failed", ex.Message); }
            finally { EndBusy(); }
        }

        private async void SaveImage_Click(object sender, RoutedEventArgs e)
            => await SaveMatAsync(_current[0], Path.GetFileNameWithoutExtension(_imageName) + "_result");

        private void ClearImage_Click(object sender, RoutedEventArgs e)
        {
            _imageSrc?.Dispose(); _imageSrc = null; _imageName = "";
            ClearMode(0);
        }

        // =============================================================== WEBCAM mode
        private async void StartCam_Click(object sender, RoutedEventArgs e)
        {
            if (!RequireModel()) return;
            if (_cams.Count == 0) await RescanCamerasAsync();
            if (_cams.Count == 0) { ShowMessage("No camera found", "No webcam could be opened. Connect one and press Rescan."); return; }
            StartCamera();
        }

        private void StartCamera()
        {
            int idx = _cams[_camPos];
            StartStream(() =>
            {
                var cap = new VideoCapture(idx, VideoCaptureAPIs.DSHOW);
                if (cap.IsOpened())
                {
                    cap.Set(VideoCaptureProperties.FrameWidth, 1280);
                    cap.Set(VideoCaptureProperties.FrameHeight, 720);
                }
                return cap;
            }, false);
            SetStatus($"Webcam #{idx} started");
        }

        private async void StopCam_Click(object sender, RoutedEventArgs e)
        {
            await StopStreamAsync();
            SetStatus("Webcam stopped");
        }

        private async void SwapCam_Click(object sender, RoutedEventArgs e)
        {
            if (_cams.Count < 2) return;
            bool wasRunning = _streaming;
            await StopStreamAsync();
            _camPos = (_camPos + 1) % _cams.Count;
            UpdateSourceText();
            SetStatus($"Switched to camera #{_cams[_camPos]}");
            if (wasRunning) StartCamera();
        }

        private async void Rescan_Click(object sender, RoutedEventArgs e) => await RescanCamerasAsync();

        private async Task RescanCamerasAsync()
        {
            await StopStreamAsync();
            BeginBusy("Scanning for cameras …");
            try
            {
                _cams = await Task.Run(() =>
                {
                    var list = new List<int>();
                    for (int i = 0; i < 6; i++)
                    {
                        using var cap = new VideoCapture(i, VideoCaptureAPIs.DSHOW);
                        if (cap.IsOpened()) list.Add(i);
                    }
                    return list;
                });
                _camPos = Math.Min(_camPos, Math.Max(0, _cams.Count - 1));
                SetStatus(_cams.Count == 0 ? "No cameras found" : $"{_cams.Count} camera(s) found: #{string.Join(", #", _cams)}");
            }
            catch (Exception ex) { SetStatus("Camera scan failed: " + ex.Message); }
            finally { EndBusy(); UpdateSourceText(); }
        }

        private async void Capture_Click(object sender, RoutedEventArgs e)
        {
            var m = _current[1];
            if (m == null) return;
            try
            {
                string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyPictures), "Makers YOLOv9 Captures");
                Directory.CreateDirectory(dir);
                string file = Path.Combine(dir, $"capture_{DateTime.Now:yyyyMMdd_HHmmss}.png");
                Cv2.ImEncode(".png", m, out byte[] buf);
                await File.WriteAllBytesAsync(file, buf);
                SetStatus($"Captured → {file}");
            }
            catch (Exception ex) { ShowMessage("Capture failed", ex.Message); }
        }

        private async void ClearCam_Click(object sender, RoutedEventArgs e)
        {
            await StopStreamAsync();
            ClearMode(1);
        }

        // =============================================================== VIDEO mode
        private async void SelectVideo_Click(object sender, RoutedEventArgs e)
        {
            if (!RequireModel()) return;
            var f = await PickFileAsync(".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm");
            if (f == null) return;
            await StopStreamAsync();
            _videoPath = f.Path;
            UpdateSourceText();
            StartVideo();
        }

        private void StartVideo()
        {
            string path = _videoPath!;
            StartStream(() => new VideoCapture(path), true);
            SetStatus($"Playing {Path.GetFileName(path)}");
        }

        private void PlayPause_Click(object sender, RoutedEventArgs e)
        {
            if (_videoPath == null || !RequireModel()) return;
            if (!_streaming) { StartVideo(); return; }
            _paused = !_paused;
            if (_paused) _gate.Reset(); else _gate.Set();
            SetStatus(_paused ? "Video paused" : "Video playing");
            UpdateUi();
        }

        private async void StopVideo_Click(object sender, RoutedEventArgs e)
        {
            await StopStreamAsync();
            VideoProgress.Value = 0;
            SetStatus("Video stopped");
        }

        private async void ClearVideo_Click(object sender, RoutedEventArgs e)
        {
            await StopStreamAsync();
            _videoPath = null;
            VideoProgress.Value = 0;
            ClearMode(2);
        }

        // =============================================================== FOLDER mode
        private async void LoadFolder_Click(object sender, RoutedEventArgs e)
        {
            if (!RequireModel()) return;
            var picker = new FolderPicker { SuggestedStartLocation = PickerLocationId.PicturesLibrary };
            picker.FileTypeFilter.Add("*");
            InitializeWithWindow.Initialize(picker, _hwnd);
            var folder = await picker.PickSingleFolderAsync();
            if (folder == null) return;

            _folderFiles = Directory.EnumerateFiles(folder.Path)
                .Where(f => ImageExts.Contains(Path.GetExtension(f).ToLowerInvariant())).ToArray();
            _folderPath = folder.Path;
            _folderSel = Array.Empty<string>();
            UpdateSourceText();
            if (_folderFiles.Length == 0)
            {
                ShowMessage("No images", "The selected folder contains no supported images.");
                UpdateUi();
                return;
            }
            SetStatus($"{_folderFiles.Length} images found in {folder.Name}");
            await RunFolderAsync(true);                      // immediate inference
        }

        private async void Shuffle_Click(object sender, RoutedEventArgs e) => await RunFolderAsync(true);

        private async Task RunFolderAsync(bool reshuffle)
        {
            if (_folderFiles.Length == 0 || !RequireModel()) return;
            if (reshuffle || _folderSel.Length == 0)
                _folderSel = _folderFiles.OrderBy(_ => _rng.Next()).Take(4).ToArray();

            BeginBusy($"Running inference on {_folderSel.Length} images …");
            try
            {
                var sel = _folderSel; float c = _conf, i = _iou;
                var (mosaic, dets, ms, ok) = await Task.Run(() => BuildMosaic(sel, c, i));
                ShowMat(mosaic, 3);
                UpdateDetections(dets, ms);
                SetResolution(mosaic);
                SetStatus($"Folder — {ok} image(s), {dets.Count} object(s), {ms:F0} ms total");
            }
            catch (Exception ex) { ShowMessage("Inference failed", ex.Message); }
            finally { EndBusy(); }
        }

        private (Mat, List<Det>, double, int) BuildMosaic(string[] paths, float conf, float iou)
        {
            const int cols = 2, rows = 2, cw = 1280, ch = 720;   // 2x2 grid, 2560 x 1440 (16:9 cells)
            var canvas = new Mat(rows * ch, cols * cw, MatType.CV_8UC3, new Scalar(28, 28, 28));
            var all = new List<Det>();
            int ok = 0; var sw = Stopwatch.StartNew();

            for (int n = 0; n < paths.Length && n < cols * rows; n++)
            {
                using var img = Cv2.ImDecode(File.ReadAllBytes(paths[n]), ImreadModes.Color);
                if (img.Empty()) continue;
                var d = Detect(img, conf, iou);
                all.AddRange(d);

                // resize first, then draw boxes/labels at cell resolution -> crisp text and lines
                double s = Math.Min(cw / (double)img.Width, ch / (double)img.Height);
                int nw = Math.Max(1, (int)(img.Width * s)), nh = Math.Max(1, (int)(img.Height * s));
                using var small = new Mat();
                Cv2.Resize(img, small, new OpenCvSharp.Size(nw, nh), 0, 0,
                           s < 1.0 ? InterpolationFlags.Area : InterpolationFlags.Lanczos4);
                float fs = (float)s;
                var scaled = d.Select(x => new Det(x.X1 * fs, x.Y1 * fs, x.X2 * fs, x.Y2 * fs, x.Score, x.Cls)).ToList();
                Draw(small, scaled);

                var roi = new OpenCvSharp.Rect((n % cols) * cw + (cw - nw) / 2, (n / cols) * ch + (ch - nh) / 2, nw, nh);
                using var sub = new Mat(canvas, roi);
                small.CopyTo(sub);
                ok++;
            }
            sw.Stop();
            return (canvas, all, sw.Elapsed.TotalMilliseconds, ok);
        }

        private async void SaveFolder_Click(object sender, RoutedEventArgs e)
            => await SaveMatAsync(_current[3], "folder_grid_result");

        private void ClearFolder_Click(object sender, RoutedEventArgs e)
        {
            _folderFiles = Array.Empty<string>(); _folderSel = Array.Empty<string>(); _folderPath = "";
            ClearMode(3);
        }

        // =============================================================== Streaming engine
        private void StartStream(Func<VideoCapture> open, bool isVideo)
        {
            var cts = new CancellationTokenSource();
            _cts = cts;
            _gate.Set();
            _streaming = true; _paused = false;
            int mode = _mode;
            _streamTask = Task.Run(() => StreamLoop(open, isVideo, mode, cts));
            UpdateUi();
        }

        private async Task StopStreamAsync()
        {
            var t = _streamTask;
            if (t == null) { _streaming = false; _paused = false; return; }
            _cts?.Cancel();
            _gate.Set();
            try { await t; } catch { }
            _streamTask = null; _streaming = false; _paused = false;
            UpdateUi();
        }

        private void StreamLoop(Func<VideoCapture> open, bool isVideo, int mode, CancellationTokenSource cts)
        {
            var ct = cts.Token;
            string? endMsg = null;
            VideoCapture? cap = null;
            try
            {
                cap = open();
                if (!cap.IsOpened()) endMsg = isVideo ? "Cannot open video file" : "Cannot open webcam";
                else
                {
                    double total = isVideo ? cap.FrameCount : 0;
                    double fps = 0; int misses = 0;
                    var sw = new Stopwatch();
                    while (!ct.IsCancellationRequested)
                    {
                        _gate.Wait(ct);
                        sw.Restart();
                        var frame = new Mat();
                        if (!cap.Read(frame) || frame.Empty())
                        {
                            frame.Dispose();
                            if (isVideo) { endMsg = "Video finished"; break; }
                            if (++misses > 60) { endMsg = "Webcam stopped delivering frames"; break; }
                            Thread.Sleep(15); continue;
                        }
                        misses = 0;
                        var dets = Detect(frame, _conf, _iou);
                        Draw(frame, dets);
                        double ms = sw.Elapsed.TotalMilliseconds;
                        double inst = 1000.0 / Math.Max(ms, 0.001);
                        fps = fps == 0 ? inst : fps * 0.9 + inst * 0.1;
                        double prog = total > 0 ? cap.PosFrames / total * 100.0 : 0;
                        PostFrame(frame, mode, dets, ms, fps, prog);
                    }
                }
            }
            catch (OperationCanceledException) { }
            catch (Exception ex) { endMsg = "Stream error: " + ex.Message; }
            finally { cap?.Dispose(); }

            if (!ct.IsCancellationRequested)
                DispatcherQueue.TryEnqueue(() => OnStreamEnded(cts, endMsg ?? "Stream ended"));
        }

        private void PostFrame(Mat frame, int mode, List<Det> dets, double ms, double fps, double prog)
        {
            if (Interlocked.Exchange(ref _uiPending, 1) == 1) { frame.Dispose(); return; }   // UI busy → drop frame
            bool queued = DispatcherQueue.TryEnqueue(() =>
            {
                try
                {
                    ShowMat(frame, mode);
                    FpsText.Text = $"FPS {fps:F1}  ·  {ms:F0} ms";
                    VideoProgress.Value = prog;
                    UpdateDetections(dets, ms);
                    SetResolution(frame);
                }
                finally { Interlocked.Exchange(ref _uiPending, 0); }
            });
            if (!queued) { frame.Dispose(); Interlocked.Exchange(ref _uiPending, 0); }
        }

        private void OnStreamEnded(CancellationTokenSource cts, string msg)
        {
            if (!ReferenceEquals(cts, _cts)) return;
            _streaming = false; _paused = false; _streamTask = null;
            SetStatus(msg);
            UpdateUi();
        }

        // =============================================================== Rendering
        private void ShowMat(Mat m, int mode)
        {
            _current[mode]?.Dispose();
            _current[mode] = m;
            if (_mode == mode)
            {
                Render(m);
                if (Placeholder.Visibility == Visibility.Visible || _busy == 0 && VideoProgress.Visibility != Visibility.Visible && mode == 2)
                    UpdateUi();
            }
            else UpdateUi();
        }

        private void Render(Mat m)
        {
            // WinUI's Image downsamples big bitmaps with a low-quality filter (looks blurry).
            // So we pre-scale to the exact on-screen pixel size using INTER_AREA (high quality).
            Mat? tmp = null;
            Mat src = m;
            if (DisplayImage.Parent is FrameworkElement host && host.ActualWidth > 40 && host.ActualHeight > 40)
            {
                double sc = RootGrid.XamlRoot?.RasterizationScale ?? 1.0;
                double aw = (host.ActualWidth - 20) * sc, ah = (host.ActualHeight - 20) * sc;
                double f = Math.Min(aw / m.Width, ah / m.Height);
                if (f < 1.0)
                {
                    tmp = new Mat();
                    Cv2.Resize(m, tmp, new OpenCvSharp.Size(Math.Max(1, (int)(m.Width * f)), Math.Max(1, (int)(m.Height * f))),
                               0, 0, InterpolationFlags.Area);
                    src = tmp;
                }
            }

            using var bgra = new Mat();
            Cv2.CvtColor(src, bgra, ColorConversionCodes.BGR2BGRA);
            tmp?.Dispose();
            int w = bgra.Width, h = bgra.Height, len = w * h * 4;
            if (_wb == null || _wb.PixelWidth != w || _wb.PixelHeight != h)
            {
                _wb = new WriteableBitmap(w, h);
                DisplayImage.Source = _wb;
            }
            if (_pix.Length != len) _pix = new byte[len];
            Marshal.Copy(bgra.Data, _pix, 0, len);
            using (var s = _wb.PixelBuffer.AsStream()) s.Write(_pix, 0, len);
            _wb.Invalidate();
            Placeholder.Visibility = Visibility.Collapsed;
        }

        private void ClearMode(int mode)
        {
            _current[mode]?.Dispose(); _current[mode] = null;
            if (_mode == mode)
            {
                DisplayImage.Source = null; _wb = null;
                ClearDetections();
                SetResolution(null);
            }
            UpdateSourceText();
            UpdateUi();
            SetStatus($"{ModeNames[mode]} cleared");
        }

        private void UpdateDetections(List<Det> dets, double ms)
        {
            var groups = dets.GroupBy(d => d.Cls).OrderByDescending(g => g.Count()).ToList();
            var keys = groups.Select(g => $"{g.Key}:{g.Count()}").ToList();
            if (!keys.SequenceEqual(_detKeys))
            {
                _detKeys = keys;
                _detItems.Clear();
                foreach (var g in groups)
                {
                    var c = ColorFor(g.Key);   // same color as the box drawn on the image
                    _detItems.Add(new DetItem
                    {
                        Text = $"{ClassName(g.Key)}   ×{g.Count()}",
                        Brush = new SolidColorBrush(Windows.UI.Color.FromArgb(255, (byte)c.Val2, (byte)c.Val1, (byte)c.Val0))
                    });
                }
            }
            DetCountText.Text = dets.Count.ToString();
            InferTimeText.Text = $"{ms:F1} ms";
        }

        // =============================================================== Pickers / saving
        private async Task<StorageFile?> PickFileAsync(params string[] exts)
        {
            var p = new FileOpenPicker { ViewMode = PickerViewMode.Thumbnail };
            InitializeWithWindow.Initialize(p, _hwnd);
            foreach (var e in exts) p.FileTypeFilter.Add(e);
            return await p.PickSingleFileAsync();
        }

        private async Task SaveMatAsync(Mat? m, string suggestedName)
        {
            if (m == null) return;
            var p = new FileSavePicker { SuggestedFileName = suggestedName };
            InitializeWithWindow.Initialize(p, _hwnd);
            p.FileTypeChoices.Add("PNG image", new List<string> { ".png" });
            p.FileTypeChoices.Add("JPEG image", new List<string> { ".jpg" });
            var f = await p.PickSaveFileAsync();
            if (f == null) return;
            try
            {
                Cv2.ImEncode(Path.GetExtension(f.Path), m, out byte[] buf);
                await File.WriteAllBytesAsync(f.Path, buf);
                SetStatus($"Saved → {f.Path}");
            }
            catch (Exception ex) { ShowMessage("Save failed", ex.Message); }
        }

        // =============================================================== YOLOv9 inference
        // Expected output (same as the original WinForms app): rows of [x1, y1, x2, y2, score, class_id]
        // in model-input pixel space (e.g. 640×480).
        private List<Det> Detect(Mat bgr, float conf, float iouThr)
        {
            var sess = _session;
            if (sess == null || bgr.Empty()) return new List<Det>();
            int w = _inW, h = _inH;

            using var blob = OpenCvSharp.Dnn.CvDnn.BlobFromImage(bgr, 1.0 / 255.0, new OpenCvSharp.Size(w, h), default(Scalar), true, false);
            var data = new float[3 * w * h];
            Marshal.Copy(blob.Data, data, 0, data.Length);

            var tensor = new DenseTensor<float>(data, new[] { 1, 3, h, w });
            using var results = sess.Run(new[] { NamedOnnxValue.CreateFromTensor(_inName, tensor) });
            var output = results.First().AsEnumerable<float>().ToArray();

            const int cols = 6;
            int rows = output.Length / cols;
            float sx = bgr.Width / (float)w, sy = bgr.Height / (float)h;
            var cand = new List<Det>();
            for (int i = 0; i < rows; i++)
            {
                float score = output[i * cols + 4];
                if (score < conf) continue;
                int cls = (int)output[i * cols + 5];
                if (cls < 0) continue;
                cand.Add(new Det(output[i * cols] * sx, output[i * cols + 1] * sy,
                                 output[i * cols + 2] * sx, output[i * cols + 3] * sy, score, cls));
            }
            return Nms(cand, iouThr);
        }

        private static List<Det> Nms(List<Det> dets, float iouThr)
        {
            var keep = new List<Det>();
            foreach (var c in dets.OrderByDescending(d => d.Score))
            {
                bool ok = true;
                foreach (var k in keep)
                    if (k.Cls == c.Cls && Iou(k, c) > iouThr) { ok = false; break; }
                if (ok) keep.Add(c);
            }
            return keep;
        }

        private static float Iou(Det a, Det b)
        {
            float x1 = Math.Max(a.X1, b.X1), y1 = Math.Max(a.Y1, b.Y1);
            float x2 = Math.Min(a.X2, b.X2), y2 = Math.Min(a.Y2, b.Y2);
            float inter = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
            float areaA = (a.X2 - a.X1) * (a.Y2 - a.Y1), areaB = (b.X2 - b.X1) * (b.Y2 - b.Y1);
            return inter / (areaA + areaB - inter + 1e-6f);
        }

        private static string ClassName(int id) => id >= 0 && id < Classes.Length ? Classes[id] : $"class {id}";

        private static void Draw(Mat img, List<Det> dets)
        {
            int side = Math.Max(img.Width, img.Height);
            double fs = Math.Clamp(side / 1500.0, 0.5, 1.8);
            int th = Math.Max(2, side / 600), tth = Math.Max(1, th / 2);

            foreach (var d in dets)
            {
                int x1 = Math.Clamp((int)d.X1, 0, img.Width - 1), y1 = Math.Clamp((int)d.Y1, 0, img.Height - 1);
                int x2 = Math.Clamp((int)d.X2, 0, img.Width - 1), y2 = Math.Clamp((int)d.Y2, 0, img.Height - 1);
                var col = ColorFor(d.Cls);
                Cv2.Rectangle(img, new OpenCvSharp.Point(x1, y1), new OpenCvSharp.Point(x2, y2), col, th);

                string label = $"{ClassName(d.Cls)} {d.Score:P0}";
                var ts = Cv2.GetTextSize(label, HersheyFonts.HersheySimplex, fs, tth, out int bl);
                int boxH = ts.Height + bl + 6;
                int top = y1 - boxH; if (top < 0) top = y1;
                int right = Math.Min(x1 + ts.Width + 8, img.Width - 1);
                Cv2.Rectangle(img, new OpenCvSharp.Point(x1, top), new OpenCvSharp.Point(right, top + boxH), col, -1);
                Cv2.PutText(img, label, new OpenCvSharp.Point(x1 + 4, top + ts.Height + 2),
                            HersheyFonts.HersheySimplex, fs, new Scalar(20, 20, 20), tth, LineTypes.AntiAlias);
            }
        }

        private static Scalar ColorFor(int id)
        {
            double h = ((id * 0.61803398875) % 1.0) * 6.0, s = 0.65, v = 1.0;
            int i = (int)h; double f = h - i;
            double p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
            (double r, double g, double b) = i switch
            {
                0 => (v, t, p), 1 => (q, v, p), 2 => (p, v, t),
                3 => (p, q, v), 4 => (t, p, v), _ => (v, p, q)
            };
            return new Scalar(b * 255, g * 255, r * 255);   // BGR
        }
    }
}