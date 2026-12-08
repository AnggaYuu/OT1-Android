package io.github.octopath1recomp;

import android.app.Activity;
import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ShortcutInfo;
import android.content.pm.ShortcutManager;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.drawable.Icon;
import android.net.Uri;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import android.opengl.GLES20;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import android.provider.Settings;
import android.system.Os;
import android.text.TextUtils;
import android.view.DisplayCutout;
import android.view.Gravity;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.animation.DecelerateInterpolator;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Octopath Traveler Android Launcher:
 * Authentic OT2 sharp smoky-charcoal/ivory menu style, HD-2D Lantern & Bokeh live backdrop
 * or custom gallery wallpaper, Compass & Stage Curtain startup intro, intuitive 3-level
 * controller navigation (Left Rail -> Sub-Tab Bar -> Settings Rows with full wrap-around),
 * live GPU/Auto effect readouts, Quick Performance Profiles, and 100% config.txt compatibility.
 */
public class Launcher extends Activity {
    static final String DATA = "Octopath Traveler";

    static final int TAB_PLAY = 0;
    static final int TAB_DISPLAY = 1;
    static final int TAB_PERFORMANCE = 2;
    static final int TAB_CONTROLS = 3;
    static final int TAB_FILES = 4;
    static final int TAB_COUNT = 5;

    // 3-Level Console Controller Focus Zones
    static final int ZONE_RAIL = 0;
    static final int ZONE_SUBTAB = 1;
    static final int ZONE_ROWS = 2;

    static final int PICK_ZIP = 1, PICK_FOLDER = 2, PICK_GAME = 3, PICK_KEYS = 4,
            PICK_ICON = 5, PREPARE = 6, PICK_DRIVER = 8, PICK_WALLPAPER = 9;

    static final class Option {
        final int tab, subTab;
        final String key, es, en;
        final String descEs, descEn;
        final String[] values, labelsEs, labelsEn;
        final boolean modal;
        final boolean omitWhenZero; // index 0 = Auto (omits key from config.txt)
        int pick;
        View rowView;
        TextView descView;
        OT2Views.SegmentedControl segView;
        OT2Views.ActionButton modalBtn;

        Option(int tab, int subTab, String key, String es, String en, String descEs, String descEn,
               String[] values, String[] labelsEs, String[] labelsEn,
               int pick, boolean modal, boolean omitWhenZero) {
            this.tab = tab;
            this.subTab = subTab;
            this.key = key;
            this.es = es;
            this.en = en;
            this.descEs = descEs;
            this.descEn = descEn;
            this.values = values;
            this.labelsEs = labelsEs;
            this.labelsEn = labelsEn;
            this.pick = pick;
            this.modal = modal;
            this.omitWhenZero = omitWhenZero;
        }
    }

    static final class CompoundEffect {
        final String id;
        final String es, en, descEs, descEn;
        final String[] labelsEs, labelsEn;
        int pick; // 0 = Auto
        View rowView;
        TextView descView;
        OT2Views.SegmentedControl segView;

        CompoundEffect(String id, String es, String en, String descEs, String descEn,
                       String[] labelsEs, String[] labelsEn) {
            this.id = id;
            this.es = es;
            this.en = en;
            this.descEs = descEs;
            this.descEn = descEn;
            this.labelsEs = labelsEs;
            this.labelsEn = labelsEn;
            this.pick = 0;
        }
    }

    final List<Option> options = new ArrayList<>();
    final List<CompoundEffect> compoundEffects = new ArrayList<>();
    final Map<String, String> config = new LinkedHashMap<>();

    // Detected GPU info & shader count (populated off main thread so startup is instant)
    private volatile String detectedGpuName = "";
    private volatile boolean gpuIsMali = false;
    private volatile boolean gpuIsLowEnd = false;
    private volatile int cachedShadersCount = 0;

    private FrameLayout rootFrame;
    private OT2BackgroundView bgView;
    private LinearLayout foregroundRoot;
    private final OT2Views.NavTabView[] navTabs = new OT2Views.NavTabView[TAB_COUNT];
    private final View[] tabPanels = new View[TAB_COUNT];
    private final LinearLayout[] tabLists = new LinearLayout[TAB_COUNT];
    private final ScrollView[] tabScrolls = new ScrollView[TAB_COUNT];
    private final OT2Views.SubTabBar[] subTabBars = new OT2Views.SubTabBar[TAB_COUNT];
    private final int[] activeSubTab = new int[TAB_COUNT];
    private final int[] subTabCount = new int[TAB_COUNT];
    private final Map<View, Integer> rowSubTabs = new HashMap<>();
    private int activeTab = TAB_PLAY;

    // 3-level physical controller navigation state
    private OT2Views.ControllerHintBar controllerHintBar;
    private boolean controllerMode = false;
    private int focusZone = ZONE_RAIL;
    private int focusedRowIdx = 0;
    private int focusedBtnIdx = 0;
    private int stickDirY = 0;
    private int stickDirX = 0;
    private boolean ltDown = false;
    private boolean rtDown = false;
    private long lastTriggerMs = 0L;
    private final Handler stickRepeatHandler = new Handler(Looper.getMainLooper());
    private final Runnable stickRepeatTask = new Runnable() {
        @Override
        public void run() {
            if (stickDirY != 0) {
                onControllerVertical(stickDirY);
                stickRepeatHandler.postDelayed(this, 125L);
            } else if (stickDirX != 0) {
                onControllerHorizontal(stickDirX);
                stickRepeatHandler.postDelayed(this, 145L);
            }
        }
    };

    // Hybrid PLAY buttons & landing-page status widgets
    private OT2Views.ActionButton heroPlay;
    private OT2Views.ActionButton pinnedPlay;
    private TextView railStatusText;
    private TextView heroStatusTitle;
    private TextView heroStatusBody;
    private OT2Views.RowCardLayout heroStatusCard;
    private OT2Views.SetupChecklistBar setupChecklistBar;

    // Top-right clickable Spec Badges on Landing Page
    private OT2Views.SpecBadge specRes;
    private OT2Views.SpecBadge specFps;
    private OT2Views.SpecBadge specGfx;
    private OT2Views.SpecBadge specSharp;

    // Quick preset bar & live subtitles
    private OT2Views.SegmentedControl quickPresetSeg;
    private TextView gameSub;
    private TextView keysSub;
    private TextView prepareSub;
    private TextView driverSub;
    private TextView effectsResetSub;
    private TextView wpSub;
    private View wpMotionRow;
    private OT2Views.SegmentedControl wpMotionSeg;
    private View wpDimRow;
    private OT2Views.SegmentedControl wpDimSeg;
    private OT2Views.SegmentedControl sfxSeg;
    private OT2Views.SegmentedControl hapticsSeg;

    private Bitmap currentWallpaperBmp;
    private boolean hasPausedOnce = false;
    private boolean launchingGame = false;
    private OT2Views.IntroOverlayView introOverlay;
    private OT2Views.LaunchOverlayView launchOverlay;

    String t(String spanish, String english) { return Lang.t(spanish, english); }

    String label(Option o) { return t(o.labelsEs[o.pick], o.labelsEn[o.pick]); }

    String[] labelsOf(Option o) {
        String[] out = new String[o.values.length];
        for (int i = 0; i < o.values.length; i++) out[i] = t(o.labelsEs[i], o.labelsEn[i]);
        return out;
    }

    String[] labelsOf(CompoundEffect ce) {
        String[] out = new String[ce.labelsEn.length];
        for (int i = 0; i < ce.labelsEn.length; i++) out[i] = t(ce.labelsEs[i], ce.labelsEn[i]);
        return out;
    }

    Option findOption(String key) {
        for (Option o : options) {
            if (key.equals(o.key)) return o;
        }
        return null;
    }

    CompoundEffect findCompound(String id) {
        for (CompoundEffect ce : compoundEffects) {
            if (id.equals(ce.id)) return ce;
        }
        return null;
    }

    static File dataDir() { return new File(Environment.getExternalStorageDirectory(), DATA); }

    static final class Api30Helper {
        static boolean isExternalStorageManager() {
            return Environment.isExternalStorageManager();
        }
    }

    static final class Api31Helper {
        static void hookSplashExit(Activity activity, final Runnable onReady) {
            try {
                activity.getSplashScreen().setOnExitAnimationListener(
                        new android.window.SplashScreen.OnExitAnimationListener() {
                            @Override
                            public void onSplashScreenExit(android.window.SplashScreenView splashView) {
                                splashView.remove();
                                onReady.run();
                            }
                        });
            } catch (Throwable ignored) {
            }
        }
    }

    boolean hasAccess() {
        if (Build.VERSION.SDK_INT < 30) {
            return checkSelfPermission(android.Manifest.permission.WRITE_EXTERNAL_STORAGE)
                    == android.content.pm.PackageManager.PERMISSION_GRANTED;
        }
        return Api30Helper.isExternalStorageManager();
    }

    // ---- GPU detection for live Auto effect readouts (mirrors runtime r36 is_low_end_gpu) ----

    private void detectGpuRenderer() {
        EGLDisplay display = EGL14.EGL_NO_DISPLAY;
        EGLSurface surface = EGL14.EGL_NO_SURFACE;
        EGLContext context = EGL14.EGL_NO_CONTEXT;
        try {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
            if (display == EGL14.EGL_NO_DISPLAY) return;
            int[] ver = new int[2];
            if (!EGL14.eglInitialize(display, ver, 0, ver, 1)) return;
            int[] cfgAttr = {
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_NONE
            };
            EGLConfig[] cfgs = new EGLConfig[1];
            int[] num = new int[1];
            if (!EGL14.eglChooseConfig(display, cfgAttr, 0, cfgs, 0, 1, num, 0) || num[0] <= 0) return;
            int[] ctxAttr = { EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE };
            context = EGL14.eglCreateContext(display, cfgs[0], EGL14.EGL_NO_CONTEXT, ctxAttr, 0);
            int[] surfAttr = { EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE };
            surface = EGL14.eglCreatePbufferSurface(display, cfgs[0], surfAttr, 0);
            if (EGL14.eglMakeCurrent(display, surface, surface, context)) {
                String r = GLES20.glGetString(GLES20.GL_RENDERER);
                if (r != null) {
                    detectedGpuName = r.replace("(TM)", "").replace("  ", " ").trim();
                    classifyGpu(detectedGpuName);
                }
            }
        } catch (Throwable ignored) {
        } finally {
            try {
                if (display != EGL14.EGL_NO_DISPLAY) {
                    EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
                    if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface);
                    if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context);
                    EGL14.eglTerminate(display);
                }
            } catch (Throwable ignored) {
            }
        }
    }

    private void classifyGpu(String name) {
        String lower = name.toLowerCase(Locale.ROOT);
        gpuIsMali = lower.contains("mali") || lower.contains("immortalis");
        boolean powerVr = lower.contains("powervr") || lower.contains("img");
        boolean lowAdreno = false;
        if (lower.contains("adreno")) {
            Matcher m = Pattern.compile("(\\d{3})").matcher(lower);
            if (m.find()) {
                try {
                    int num = Integer.parseInt(m.group(1));
                    lowAdreno = (num >= 500 && num <= 618) || num == 702;
                } catch (Exception ignored) {
                }
            }
        }
        gpuIsLowEnd = gpuIsMali || lowAdreno || powerVr;
    }

    // ---- game file & keys ----

    SharedPreferences prefs() { return getSharedPreferences("game", MODE_PRIVATE); }

    String gameUri() { return prefs().getString("uri", null); }

    String gameName() { return prefs().getString("name", ""); }

    static File keysFile(Context c, String name) { return new File(new File(c.getFilesDir(), "keys"), name); }

    boolean hasKeys() { return keysFile(this, "prod.keys").length() > 0; }

    boolean gameReadable() {
        String u = gameUri();
        if (u == null) return false;
        try (ParcelFileDescriptor f = getContentResolver().openFileDescriptor(Uri.parse(u), "r")) {
            return f != null;
        } catch (Exception e) {
            return false;
        }
    }

    boolean prepared() {
        File note = new File(dataDir(), "spirv/import.txt");
        if (!note.canRead()) return false;
        try (BufferedReader r = new BufferedReader(new FileReader(note))) {
            String first = r.readLine();
            if (!gameName().equals(first)) return false;
            for (String line; (line = r.readLine()) != null; ) {
                if ("schema=3".equals(line.trim())) return true;
            }
            return false;
        } catch (Exception e) {
            return false;
        }
    }

    int cachedShaderCount() {
        return cachedShadersCount;
    }

    private void refreshShaderCountAsync() {
        new Thread(new Runnable() {
            @Override
            public void run() {
                File tsv = new File(dataDir(), "spirv/results.tsv");
                int n = 0;
                if (tsv.canRead()) {
                    try (BufferedReader r = new BufferedReader(new FileReader(tsv))) {
                        while (r.readLine() != null) n++;
                    } catch (Exception ignored) {
                    }
                }
                final int count = n;
                if (count != cachedShadersCount) {
                    cachedShadersCount = count;
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            if (!isFinishing()) updateReadiness();
                        }
                    });
                }
            }
        }, "ot2-shader-count").start();
    }

    String displayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, new String[] {OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) return c.getString(0);
        } catch (Exception ignored) {
        }
        String last = uri.getLastPathSegment();
        return last == null ? "" : last.substring(last.lastIndexOf('/') + 1);
    }

    void pick(int request, String type, boolean multiple) {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType(type);
        if (multiple) i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(i, request);
    }

    void onGamePicked(Uri uri) {
        String name = displayName(uri);
        String lower = name.toLowerCase(Locale.ROOT);
        if (!lower.endsWith(".nsp") && !lower.endsWith(".xci")) {
            tell(t("Archivo no válido", "Not a game file"),
                    t("Elige el archivo .nsp o .xci del juego base (no el de la actualización).",
                            "Choose the base game's .nsp or .xci file (not an update)."));
            return;
        }
        try {
            getContentResolver().takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (Exception ignored) {
        }
        prefs().edit().putString("uri", uri.toString()).putString("name", name).apply();
    }

    void onKeysPicked(Intent data) {
        List<Uri> uris = new ArrayList<>();
        ClipData clip = data.getClipData();
        if (clip != null) {
            for (int k = 0; k < clip.getItemCount(); k++) uris.add(clip.getItemAt(k).getUri());
        } else if (data.getData() != null) {
            uris.add(data.getData());
        }
        boolean prod = false;
        for (Uri uri : uris) {
            String name = displayName(uri).toLowerCase(Locale.ROOT);
            String target = name.contains("title") ? "title.keys" : "prod.keys";
            try (InputStream in = getContentResolver().openInputStream(uri)) {
                byte[] buf = new byte[1 << 20];
                int n = 0, r;
                while (in != null && n < buf.length && (r = in.read(buf, n, buf.length - n)) > 0) n += r;
                String text = new String(buf, 0, n, "UTF-8");
                if (target.equals("prod.keys") && !text.contains("header_key") && !text.contains("master_key_00")) continue;
                File f = keysFile(this, target);
                f.getParentFile().mkdirs();
                try (OutputStream out = new FileOutputStream(f)) {
                    out.write(buf, 0, n);
                }
                prod |= target.equals("prod.keys");
            } catch (Exception ignored) {
            }
        }
        if (!prod && !hasKeys()) {
            tell(t("Claves no válidas", "Not a keys file"),
                    t("Ese archivo no tiene las claves (header_key). Elige el prod.keys de tu consola.",
                            "That file has no keys (header_key). Choose your console's prod.keys."));
        }
    }

    void prepare() {
        Intent i = new Intent(this, ImportActivity.class);
        i.putExtra(ImportActivity.EXTRA_URI, gameUri());
        i.putExtra(ImportActivity.EXTRA_NAME, gameName());
        startActivityForResult(i, PREPARE);
    }

    boolean openGameForRuntime() {
        try {
            ParcelFileDescriptor f = getContentResolver().openFileDescriptor(Uri.parse(gameUri()), "r");
            if (f == null) return false;
            Os.setenv("NX_GAME_FD", String.valueOf(f.detachFd()), true);
            Os.setenv("NX_GAME_NAME", gameName(), true);
            Os.setenv("NX_KEYS", keysFile(this, "prod.keys").getPath(), true);
            File tk = keysFile(this, "title.keys");
            if (tk.exists()) Os.setenv("NX_TITLE_KEYS", tk.getPath(), true);
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    void onIconPicked(Uri uri) {
        try {
            Bitmap src;
            try (InputStream in = getContentResolver().openInputStream(uri)) {
                src = BitmapFactory.decodeStream(in);
            }
            if (src == null) throw new IllegalArgumentException("not a picture");
            int side = Math.min(src.getWidth(), src.getHeight());
            Bitmap square = Bitmap.createBitmap(src, (src.getWidth() - side) / 2, (src.getHeight() - side) / 2, side, side);
            Bitmap icon = Bitmap.createScaledBitmap(square, 432, 432, true);
            ShortcutManager sm = getSystemService(ShortcutManager.class);
            if (sm == null || !sm.isRequestPinShortcutSupported()) {
                tell(t("Icono", "Icon"), t("Tu pantalla de inicio no admite accesos directos.",
                        "Your home screen does not support shortcuts."));
                return;
            }
            Intent launch = new Intent(this, Launcher.class).setAction(Intent.ACTION_MAIN);
            ShortcutInfo info = new ShortcutInfo.Builder(this, "picture_" + System.currentTimeMillis())
                    .setShortLabel("Octopath")
                    .setLongLabel("Octopath Traveler")
                    .setIcon(Icon.createWithAdaptiveBitmap(icon))
                    .setIntent(launch).build();
            sm.requestPinShortcut(info, null);
            tell(t("Icono", "Icon"), t("Acepta el aviso para poner el acceso directo con tu imagen en la pantalla de inicio.",
                    "Accept the prompt to pin the shortcut with your picture to your home screen."));
        } catch (Exception e) {
            tell(t("Icono", "Icon"), t("No se pudo usar esa imagen.", "That picture could not be used."));
        }
    }

    // ---- launcher wallpaper & appearance preferences ----

    File wallpaperFile() { return new File(getFilesDir(), "launcher_wallpaper.jpg"); }

    boolean hasCustomWallpaper() { return wallpaperFile().length() > 0; }

    int wallpaperDim() { return Math.max(0, Math.min(2, prefs().getInt("wp_dim", 1))); }

    void setWallpaperDim(int level) {
        int clamped = Math.max(0, Math.min(2, level));
        prefs().edit().putInt("wp_dim", clamped).apply();
        if (bgView != null) bgView.setWallpaperDim(clamped);
    }

    boolean animatedDefaultWallpaper() {
        return prefs().getBoolean("wp_animated", true);
    }

    void setAnimatedDefaultWallpaper(boolean animated) {
        prefs().edit().putBoolean("wp_animated", animated).apply();
        if (bgView != null) bgView.setAnimatedDefault(animated);
    }

    boolean launcherSfxEnabled() {
        return prefs().getBoolean("launcher_sfx", true);
    }

    void setLauncherSfxEnabled(boolean enabled) {
        prefs().edit().putBoolean("launcher_sfx", enabled).apply();
        OT2Feedback.setSfxEnabled(enabled);
    }

    boolean launcherHapticsEnabled() {
        return prefs().getBoolean("launcher_haptics", true);
    }

    void setLauncherHapticsEnabled(boolean enabled) {
        prefs().edit().putBoolean("launcher_haptics", enabled).apply();
        OT2Feedback.setHapticsEnabled(enabled);
    }

    void loadWallpaper() {
        if (bgView != null) {
            bgView.setWallpaperDim(wallpaperDim());
            bgView.setAnimatedDefault(animatedDefaultWallpaper());
        }
        final File f = wallpaperFile();
        if (!f.canRead()) {
            if (currentWallpaperBmp != null) {
                currentWallpaperBmp.recycle();
                currentWallpaperBmp = null;
            }
            if (bgView != null) bgView.setWallpaper(null);
            return;
        }
        new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    final Bitmap bmp = BitmapFactory.decodeFile(f.getPath());
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            if (isFinishing()) {
                                if (bmp != null) bmp.recycle();
                                return;
                            }
                            if (currentWallpaperBmp != null && currentWallpaperBmp != bmp) {
                                currentWallpaperBmp.recycle();
                            }
                            currentWallpaperBmp = bmp;
                            if (bgView != null) bgView.setWallpaper(bmp);
                        }
                    });
                } catch (Exception ignored) {
                }
            }
        }, "ot2-wp-load").start();
    }

    void onWallpaperPicked(Uri uri) {
        try {
            BitmapFactory.Options bounds = new BitmapFactory.Options();
            bounds.inJustDecodeBounds = true;
            try (InputStream in = getContentResolver().openInputStream(uri)) {
                BitmapFactory.decodeStream(in, null, bounds);
            }
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
                throw new IllegalArgumentException("unreadable image");
            }
            int sample = 1;
            while ((bounds.outWidth / sample) > 2048 || (bounds.outHeight / sample) > 2048) sample *= 2;
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inSampleSize = sample;
            Bitmap decoded;
            try (InputStream in = getContentResolver().openInputStream(uri)) {
                decoded = BitmapFactory.decodeStream(in, null, opts);
            }
            if (decoded == null) throw new IllegalArgumentException("decode failed");
            File dest = wallpaperFile();
            try (OutputStream out = new FileOutputStream(dest)) {
                decoded.compress(Bitmap.CompressFormat.JPEG, 92, out);
            }
            decoded.recycle();
            loadWallpaper();
            updateAppearanceUi();
            Toast.makeText(this, t("Fondo aplicado", "Wallpaper applied"), Toast.LENGTH_SHORT).show();
        } catch (Exception e) {
            tell(t("Fondo de pantalla", "Wallpaper"),
                    t("No se pudo cargar esa imagen.", "Could not load that image."));
        }
    }

    void confirmResetWallpaper() {
        if (!hasCustomWallpaper()) {
            Toast.makeText(this, t("Ya estás usando el fondo por defecto", "Already using default wallpaper"),
                    Toast.LENGTH_SHORT).show();
            return;
        }
        OT2Views.showMessageDialog(this,
                t("Restaurar fondo", "Reset Wallpaper"),
                t("¿Quitar tu imagen personalizada y volver al fondo por defecto?",
                        "Remove your custom image and return to the default backdrop?"),
                t("RESTAURAR", "RESET"),
                new Runnable() {
                    @Override
                    public void run() {
                        wallpaperFile().delete();
                        loadWallpaper();
                        updateAppearanceUi();
                        Toast.makeText(Launcher.this, t("Fondo por defecto restaurado", "Default wallpaper restored"),
                                Toast.LENGTH_SHORT).show();
                    }
                },
                null, null,
                t("CANCELAR", "CANCEL"));
    }

    void updateAppearanceUi() {
        boolean custom = hasCustomWallpaper();
        if (wpSub != null) {
            wpSub.setText(custom
                    ? t("Imagen personalizada activa", "Custom image active")
                    : t("Usando carta náutica y brújula real", "Using default Sea Chart & Real Compass"));
        }
        if (wpDimRow != null) {
            float a = custom ? 1.0f : 0.36f;
            wpDimRow.setTag(a);
            wpDimRow.setAlpha(a);
        }
        if (wpDimSeg != null) {
            wpDimSeg.setEnabled(custom);
            wpDimSeg.setSelectedIndex(wallpaperDim());
        }
        if (wpMotionRow != null) {
            float a = custom ? 0.36f : 1.0f;
            wpMotionRow.setTag(a);
            wpMotionRow.setAlpha(a);
        }
        if (wpMotionSeg != null) {
            wpMotionSeg.setEnabled(!custom);
            wpMotionSeg.setSelectedIndex(animatedDefaultWallpaper() ? 1 : 0);
        }
        if (sfxSeg != null) sfxSeg.setSelectedIndex(launcherSfxEnabled() ? 1 : 0);
        if (hapticsSeg != null) hapticsSeg.setSelectedIndex(launcherHapticsEnabled() ? 1 : 0);
    }

    // ---- data validation ----

    boolean hasData() {
        return new File(dataDir(), "exefs/main").canRead() || new File(dataDir(), "analysis/main.bin").canRead();
    }

    static final String[] KNOWN_BUILDS = {
        // Octopath Traveler (1): build IDs not collected yet; empty = accept any build.
    };

    String wrongBuild() {
        if (KNOWN_BUILDS.length == 0) return null;
        File main = new File(dataDir(), "exefs/main");
        if (!main.canRead()) return null;
        byte[] id = new byte[8];
        try (java.io.RandomAccessFile f = new java.io.RandomAccessFile(main, "r")) {
            f.seek(0x40);
            f.readFully(id);
        } catch (java.io.IOException e) {
            return "?";
        }
        StringBuilder hex = new StringBuilder();
        for (byte b : id) hex.append(String.format("%02X", b & 0xFF));
        String have = hex.toString();
        for (String k : KNOWN_BUILDS) {
            if (have.equals(k)) return null;
        }
        return have;
    }

    // ---- lifecycle ----

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN);
        if (Build.VERSION.SDK_INT >= 28) {
            WindowManager.LayoutParams lp = getWindow().getAttributes();
            lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            getWindow().setAttributes(lp);
        }
        hideSystemBars();
        OT2Feedback.setSfxEnabled(launcherSfxEnabled());
        OT2Feedback.setHapticsEnabled(launcherHapticsEnabled());

        initOptions();
        boolean playIntro = (state == null);
        buildUi(playIntro);
        loadWallpaper();
        // Run audio synth, EGL GPU probe, and shader count off the UI thread for instant cold start
        new Thread(new Runnable() {
            @Override
            public void run() {
                OT2Feedback.init(Launcher.this);
                detectGpuRenderer();
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        if (!isFinishing()) {
                            syncOptionViews();
                            showDriver();
                            updateReadiness();
                        }
                    }
                });
            }
        }, "ot2-cold-init").start();
        if (playIntro && Build.VERSION.SDK_INT >= 31) {
            Api31Helper.hookSplashExit(this, new Runnable() {
                @Override
                public void run() { startPendingIntro(); }
            });
        }
    }

    private void startPendingIntro() {
        if (introOverlay != null) {
            final OT2Views.IntroOverlayView v = introOverlay;
            introOverlay = null;
            v.post(new Runnable() {
                @Override
                public void run() { v.play(); }
            });
        }
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) {
            hideSystemBars();
            if (introOverlay != null) {
                if (Build.VERSION.SDK_INT >= 31) {
                    introOverlay.postDelayed(new Runnable() {
                        @Override
                        public void run() { startPendingIntro(); }
                    }, 60);
                } else {
                    startPendingIntro();
                }
            }
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        hasPausedOnce = true;
        if (bgView != null) bgView.setHostResumed(false);
        stickDirX = 0;
        stickDirY = 0;
        stickRepeatHandler.removeCallbacks(stickRepeatTask);
    }

    @Override
    protected void onResume() {
        super.onResume();
        launchingGame = false;
        if (launchOverlay != null && rootFrame != null) {
            rootFrame.removeView(launchOverlay);
            launchOverlay = null;
        }
        hideSystemBars();
        refresh();
        refreshShaderCountAsync();
        if (bgView != null) {
            bgView.setHostResumed(true);
            if (hasPausedOnce) bgView.nudgeCrest();
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        OT2Feedback.release();
        if (currentWallpaperBmp != null) {
            currentWallpaperBmp.recycle();
            currentWallpaperBmp = null;
        }
    }

    @SuppressWarnings("deprecation")
    private void hideSystemBars() {
        View decor = getWindow().getDecorView();
        decor.setSystemUiVisibility(
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                        | View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                        | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                        | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_FULLSCREEN);
    }

    // ---- Plain-English / Spanish Option Definitions ----

    private void initOptions() {
        options.clear();
        compoundEffects.clear();

        // DISPLAY -> Sub 0: Screen
        options.add(new Option(TAB_DISPLAY, 0, "RESOLUTION",
                "Resolución", "Resolution",
                "Más alta se ve más nítida; más baja da más FPS",
                "Higher looks sharper; lower runs faster",
                new String[] {"360p", "480p", "540p", "720p", "1080p"},
                new String[] {"360P", "480P", "540P", "720P", "1080P"},
                new String[] {"360P", "480P", "540P", "720P", "1080P"},
                3, false, false));
        options.add(new Option(TAB_DISPLAY, 0, "NX_HUD_1080",
                "Nitidez de menús", "Menu Sharpness",
                "720p es más rápida; 1080p deja textos y menús más finos",
                "720p is faster; 1080p makes text and menus crisper",
                new String[] {"0", "1"},
                new String[] {"720P", "1080P"},
                new String[] {"720P", "1080P"},
                0, false, false));
        options.add(new Option(TAB_DISPLAY, 0, "NX_STRETCH",
                "Llenar toda la pantalla", "Fill Whole Screen",
                "Estira la imagen para quitar barras negras laterales",
                "Stretches the picture to remove black side bars",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                0, false, false));
        options.add(new Option(TAB_DISPLAY, 0, "language",
                "Idioma del juego", "Game Language",
                "Idioma de textos y subtítulos dentro del juego",
                "Language for in-game text and subtitles",
                new String[] {"auto", "en-US", "es", "fr", "de", "it", "ja", "ko", "zh-Hans", "zh-Hant"},
                new String[] {"Automático", "English", "Español", "Français", "Deutsch",
                        "Italiano", "日本語", "한국어", "简体中文", "繁體中文"},
                new String[] {"Automatic", "English", "Español", "Français", "Deutsch",
                        "Italiano", "日本語", "한국어", "简体中文", "繁體中文"},
                0, true, false));

        // DISPLAY -> Sub 1: Clarity
        options.add(new Option(TAB_DISPLAY, 1, "NX_MALI_CAS",
                "Nitidez de imagen", "Picture Sharpness",
                "Realza paisajes y sprites sin bordes raros",
                "Makes scenery and pixel art look crisper",
                new String[] {"0", "1", "2", "3"},
                new String[] {"NO", "BAJA", "MEDIA", "ALTA"},
                new String[] {"OFF", "LOW", "MED", "HIGH"},
                2, false, false));
        options.add(new Option(TAB_DISPLAY, 1, "NX_SKIP_FXAA",
                "Suavizado de bordes (FXAA)", "Edge Smoothing (FXAA)",
                "Desactivado se ve más nítido en pixel art y va más rápido",
                "Off looks sharper on pixel art and runs faster",
                new String[] {"1", "0"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                0, false, false));
        options.add(new Option(TAB_DISPLAY, 1, "NX_LOD_BIAS",
                "Claridad de suelo y paredes", "Ground & Wall Clarity",
                "Nítido mantiene el detalle lejano; Suave ayuda en móviles antiguos",
                "Sharp keeps distant textures clear; Soft can help older phones",
                new String[] {"0", "0.5", "1"},
                new String[] {"NÍTIDO", "NORMAL", "SUAVE"},
                new String[] {"SHARP", "NORMAL", "SOFT"},
                0, false, false));
        options.add(new Option(TAB_DISPLAY, 1, "NX_FSR",
                "Superresolución (FSR)", "Super Resolution (FSR)",
                "Reescalado extra sobre la imagen final",
                "Extra upscaling pass for the final picture",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                0, false, false));

        // PERFORMANCE -> Sub 0: Speed
        options.add(new Option(TAB_PERFORMANCE, 0, "NX_FPS_CAP",
                "Límite de FPS", "Frame Rate Limit",
                "30 es el original; 40 se siente muy fluido en pantallas de 120 Hz",
                "30 is original; 40 feels smooth on 120 Hz screens",
                new String[] {"30", "40", "45", "50", "60"},
                new String[] {"30", "40", "45", "50", "60"},
                new String[] {"30", "40", "45", "50", "60"},
                0, false, false));
        options.add(new Option(TAB_PERFORMANCE, 0, "GRAPHICS",
                "Nivel gráfico", "Graphics Preset",
                "Ajusta automáticamente los efectos visuales según tu teléfono",
                "Sets automatic visual effects for your phone",
                new String[] {"low", "medium", "high"},
                new String[] {"BAJO", "MEDIO", "ALTO"},
                new String[] {"LOW", "MED", "HIGH"},
                0, false, false));
        options.add(new Option(TAB_PERFORMANCE, 0, "NX_REPLAY_THREAD",
                "Renderizado multihilo", "Multi-Thread Rendering",
                "Reparte el trabajo gráfico entre núcleos para más FPS",
                "Splits graphics work across CPU cores for higher FPS",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                0, false, false));
        options.add(new Option(TAB_PERFORMANCE, 0, "NX_ASYNC_PIPELINES",
                "Carga fluida de efectos", "Smooth Loading",
                "Evita pequeños parones cuando aparecen efectos nuevos",
                "Prevents freezes when new effects appear",
                new String[] {"2", "1", "0"},
                new String[] {"LISTO", "TODO", "NO"},
                new String[] {"SMART", "ALL", "OFF"},
                0, false, false));
        options.add(new Option(TAB_PERFORMANCE, 0, "NX_SHOW_FPS",
                "Contador de FPS", "FPS Counter",
                "Muestra los fotogramas por segundo en la esquina al jugar",
                "Shows live frame rate in the corner while playing",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                0, false, false));

        // PERFORMANCE -> Sub 1: Effects (Auto omits key from config.txt)
        options.add(new Option(TAB_PERFORMANCE, 1, "NX_SHADOWS",
                "Sombras", "Shadows",
                "Activa o desactiva las sombras de personajes y escenarios",
                "Turns character and world shadows on or off",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                1, false, false));

        compoundEffects.add(new CompoundEffect("SHADOW_QUALITY",
                "Detalle de sombras", "Shadow Detail",
                "Más alto hace las sombras más limpias",
                "Higher makes shadows cleaner",
                new String[] {"AUTO", "BAJO", "NORMAL", "ALTO"},
                new String[] {"AUTO", "LOW", "NORMAL", "HIGH"}));
        compoundEffects.add(new CompoundEffect("BLOOM_QUALITY",
                "Brillo de luces (Bloom)", "Light Glow (Bloom)",
                "Resplandor suave alrededor de faroles, fuego y magia",
                "Soft glow around lanterns, fire, and magic",
                new String[] {"AUTO", "ALTO", "RÁPIDO", "NO"},
                new String[] {"AUTO", "HIGH", "FAST", "OFF"}));

        options.add(new Option(TAB_PERFORMANCE, 1, "NX_MALI_SKIP_BOKEH_DOF",
                "Desenfoque de fondo", "Background Blur",
                "Desenfoca el fondo lejano para el estilo maqueta HD-2D",
                "Blurs far-away scenery for the miniature diorama look",
                new String[] {"", "0", "1"},
                new String[] {"AUTO", "SÍ", "NO"},
                new String[] {"AUTO", "ON", "OFF"},
                0, false, true));
        options.add(new Option(TAB_PERFORMANCE, 1, "NX_MALI_SKIP_SLATE_BLUR",
                "Fondo borroso en combate", "Battle Menu Blur",
                "Efecto cristal tras los menús de batalla",
                "Frosted blur behind menus in combat",
                new String[] {"", "0", "1"},
                new String[] {"AUTO", "SÍ", "NO"},
                new String[] {"AUTO", "ON", "OFF"},
                0, false, true));
        options.add(new Option(TAB_PERFORMANCE, 1, "NX_MALI_SKIP_SSR",
                "Reflejos en agua y suelo", "Water Reflections",
                "Reflejos extra en lagos, mar y piedra húmeda",
                "Extra reflections on lakes, sea, and wet stone",
                new String[] {"", "0", "1"},
                new String[] {"AUTO", "SÍ", "NO"},
                new String[] {"AUTO", "ON", "OFF"},
                0, false, true));
        options.add(new Option(TAB_PERFORMANCE, 1, "NX_MALI_SKIP_CLOUD_SHADOW",
                "Sombras de nubes", "Cloud Shadows",
                "Sombras de nubes moviéndose sobre zonas exteriores",
                "Moving cloud shadows drifting across outdoor areas",
                new String[] {"", "0", "1"},
                new String[] {"AUTO", "SÍ", "NO"},
                new String[] {"AUTO", "ON", "OFF"},
                0, false, true));
        options.add(new Option(TAB_PERFORMANCE, 1, "NX_MALI_SKIP_STORY_GLOW",
                "Destello en fichas de historia", "Character Screen Sparkle",
                "Brillo decorativo detrás de las fichas de personaje",
                "Shimmer effect on character story cards",
                new String[] {"", "0", "1"},
                new String[] {"AUTO", "SÍ", "NO"},
                new String[] {"AUTO", "ON", "OFF"},
                0, false, true));
        options.add(new Option(TAB_PERFORMANCE, 1, "NX_MALI_HALF_TEX",
                "Ahorro de memoria (3D)", "Memory Saver (3D Textures)",
                "Usa menos RAM en texturas del mundo; sprites siguen nítidos",
                "Saves RAM on world textures; character sprites stay sharp",
                new String[] {"", "1", "0"},
                new String[] {"AUTO", "SÍ", "NO"},
                new String[] {"AUTO", "ON", "OFF"},
                0, false, true));

        // CONTROLS -> Sub 0: Touch
        options.add(new Option(TAB_CONTROLS, 0, "NX_TOUCH_SHOW",
                "Botones en pantalla", "On-Screen Buttons",
                "Muestra u oculta el mando táctil virtual",
                "Show or hide the virtual touch controller",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                1, false, false));
        options.add(new Option(TAB_CONTROLS, 0, "NX_TOUCH_HIDE",
                "Botones invisibles", "Invisible Buttons",
                "Mantiene los controles activos pero sin mostrar los iconos",
                "Keep touch areas working without showing button icons",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                0, false, false));
        options.add(new Option(TAB_CONTROLS, 0, "NX_TOUCH_SIZE",
                "Tamaño de botones", "Button Size",
                "Qué tan grandes se ven los botones en pantalla",
                "How big the on-screen buttons appear",
                new String[] {"80", "100", "125"},
                new String[] {"PEQ", "NORMAL", "GRANDE"},
                new String[] {"SMALL", "NORMAL", "LARGE"},
                1, false, false));
        options.add(new Option(TAB_CONTROLS, 0, "NX_TOUCH_OPACITY",
                "Opacidad de botones", "Button Opacity",
                "Qué tan visibles se ven los botones sobre el juego",
                "How visible the touch buttons are over the game",
                new String[] {"50", "85", "100"},
                new String[] {"50%", "85%", "100%"},
                new String[] {"50%", "85%", "100%"},
                1, false, false));
        options.add(new Option(TAB_CONTROLS, 0, "NX_STICK_SENSITIVITY",
                "Velocidad de palanca", "Move Stick Speed",
                "Qué tan rápido responde la palanca táctil al mover",
                "How fast the on-screen movement stick responds",
                new String[] {"50", "75", "100", "125", "150", "200"},
                new String[] {"50%", "75%", "100%", "125%", "150%", "200%"},
                new String[] {"50%", "75%", "100%", "125%", "150%", "200%"},
                2, true, false));
        options.add(new Option(TAB_CONTROLS, 0, "NX_CAMERA_SENSITIVITY",
                "Velocidad de cámara", "Camera Drag Speed",
                "Qué tan rápido gira la cámara al deslizar el dedo",
                "How fast the camera turns when dragging on screen",
                new String[] {"50", "75", "100", "125", "150", "200", "250"},
                new String[] {"50%", "75%", "100%", "125%", "150%", "200%", "250%"},
                new String[] {"50%", "75%", "100%", "125%", "150%", "200%", "250%"},
                2, true, false));

        // CONTROLS -> Sub 1: Gamepad
        options.add(new Option(TAB_CONTROLS, 1, "NX_GAMEPAD_LAYOUT",
                "Estilo de mando físico", "Controller Button Style",
                "Ajusta botones A / B para mandos Bluetooth o USB",
                "Match A / B layout for Bluetooth or USB controllers",
                new String[] {"0", "1"},
                new String[] {"NINTENDO", "XBOX / PC"},
                new String[] {"NINTENDO", "XBOX / PC"},
                0, false, false));
        options.add(new Option(TAB_CONTROLS, 1, "NX_VIBRATION",
                "Vibración al jugar", "Game Vibration",
                "Intensidad de vibración durante el juego",
                "Rumble strength while playing",
                new String[] {"0", "50", "100"},
                new String[] {"NO", "SUAVE", "ALTA"},
                new String[] {"OFF", "LOW", "HIGH"},
                0, false, false));

        // FILES -> Sub 2: Logs
        options.add(new Option(TAB_FILES, 2, "NX_ENABLE_LOG",
                "Guardar registro (nx.log)", "Save Debug Log",
                "Guarda datos técnicos en nx.log para resolver problemas",
                "Writes technical info to nx.log for troubleshooting",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                1, false, false));
        options.add(new Option(TAB_FILES, 2, "NX_DEBUG_TRACE_BTN",
                "Botón de reporte visual", "Bug Report Trace Button",
                "Solo necesario al capturar reportes de errores gráficos",
                "Only needed when capturing visual bug reports",
                new String[] {"0", "1"},
                new String[] {"NO", "SÍ"},
                new String[] {"OFF", "ON"},
                0, false, false));
    }

    // ---- UI Construction ----

    private void buildUi(boolean playIntro) {
        FrameLayout root = new FrameLayout(this);
        rootFrame = root;
        root.setBackgroundColor(OT2Theme.INK_VOID);

        // Full-bleed Concept B HD-2D Lantern & Bokeh / Custom Wallpaper layer
        bgView = new OT2BackgroundView(this);
        root.addView(bgView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        // Foreground two-zone landscape deck with DisplayCutout safe padding
        foregroundRoot = new LinearLayout(this);
        foregroundRoot.setOrientation(LinearLayout.HORIZONTAL);
        foregroundRoot.setClipChildren(false);
        foregroundRoot.setClipToPadding(false);
        root.addView(foregroundRoot, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        foregroundRoot.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() {
            @Override
            public WindowInsets onApplyWindowInsets(View v, WindowInsets insets) {
                int left = 0, right = 0, top = 0, bottom = 0;
                if (Build.VERSION.SDK_INT >= 28) {
                    DisplayCutout dc = insets.getDisplayCutout();
                    if (dc != null) {
                        left = dc.getSafeInsetLeft();
                        right = dc.getSafeInsetRight();
                        top = dc.getSafeInsetTop();
                        bottom = dc.getSafeInsetBottom();
                    }
                }
                v.setPadding(left, top, right, bottom);
                return insets;
            }
        });

        // LEFT NAVIGATION RAIL
        LinearLayout leftRail = buildLeftRail();
        foregroundRoot.addView(leftRail, new LinearLayout.LayoutParams(
                dp(218), ViewGroup.LayoutParams.MATCH_PARENT));

        // RIGHT STAGE + ADAPTIVE CONTROLLER HINT BAR
        LinearLayout rightCol = new LinearLayout(this);
        rightCol.setOrientation(LinearLayout.VERTICAL);
        rightCol.setClipChildren(false);
        rightCol.setClipToPadding(false);
        rightCol.setPadding(dp(20), dp(14), dp(20), dp(10));
        foregroundRoot.addView(rightCol, new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.MATCH_PARENT, 1f));

        FrameLayout rightStage = new FrameLayout(this);
        rightStage.setClipChildren(false);
        rightStage.setClipToPadding(false);
        rightCol.addView(rightStage, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        controllerHintBar = new OT2Views.ControllerHintBar(this);
        controllerHintBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams hbLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(26));
        hbLp.topMargin = dp(4);
        rightCol.addView(controllerHintBar, hbLp);

        tabPanels[TAB_PLAY] = buildPlayPanel();
        tabPanels[TAB_DISPLAY] = buildDisplayPanel();
        tabPanels[TAB_PERFORMANCE] = buildPerformancePanel();
        tabPanels[TAB_CONTROLS] = buildControlsPanel();
        tabPanels[TAB_FILES] = buildFilesPanel();

        for (int i = 0; i < TAB_COUNT; i++) {
            tabPanels[i].setVisibility(i == TAB_PLAY ? View.VISIBLE : View.GONE);
            rightStage.addView(tabPanels[i], new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        }

        if (playIntro) {
            introOverlay = new OT2Views.IntroOverlayView(this);
            root.addView(introOverlay, new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        }

        setContentView(root);
        selectTab(TAB_PLAY, false);
    }

    private LinearLayout buildLeftRail() {
        LinearLayout rail = new LinearLayout(this);
        rail.setOrientation(LinearLayout.VERTICAL);
        rail.setClipChildren(false);
        rail.setClipToPadding(false);
        rail.setPadding(dp(12), dp(14), dp(6), dp(12));

        // Clean classic serif title (no duplicate version underneath)
        OT2Views.MastheadView masthead = new OT2Views.MastheadView(this);
        LinearLayout.LayoutParams mhLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(50));
        mhLp.bottomMargin = dp(10);
        rail.addView(masthead, mhLp);

        final String[] tabNames = {
            t("JUGAR", "PLAY"),
            t("PANTALLA", "DISPLAY"),
            t("RENDIMIENTO", "PERFORMANCE"),
            t("CONTROLES", "CONTROLS"),
            t("ARCHIVOS", "FILES")
        };

        LinearLayout navGroup = new LinearLayout(this);
        navGroup.setOrientation(LinearLayout.VERTICAL);
        navGroup.setClipChildren(false);
        for (int i = 0; i < TAB_COUNT; i++) {
            final int idx = i;
            OT2Views.NavTabView tab = new OT2Views.NavTabView(this, tabNames[i]);
            tab.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    selectTab(idx, true);
                }
            });
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, dp(40));
            lp.bottomMargin = dp(3);
            navGroup.addView(tab, lp);
            navTabs[i] = tab;
        }
        ScrollView navScroll = new ScrollView(this);
        navScroll.setVerticalScrollBarEnabled(false);
        navScroll.setOverScrollMode(View.OVER_SCROLL_NEVER);
        navScroll.setClipChildren(false);
        navScroll.addView(navGroup);
        rail.addView(navScroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // Hybrid Pinned PLAY plaque (hidden on TAB_PLAY, visible on Settings tabs)
        pinnedPlay = new OT2Views.ActionButton(this, t("JUGAR", "PLAY"), true, 44);
        pinnedPlay.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) { onPlayClicked(); }
        });
        LinearLayout.LayoutParams ppLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(44));
        ppLp.topMargin = dp(6);
        ppLp.leftMargin = dp(6);
        ppLp.rightMargin = dp(10);
        rail.addView(pinnedPlay, ppLp);

        // Clean tappable version + credit footer at the bottom of the rail
        LinearLayout railFooter = new LinearLayout(this);
        railFooter.setOrientation(LinearLayout.VERTICAL);
        railFooter.setPadding(dp(8), dp(6), dp(10), 0);
        railFooter.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                OT2Feedback.click(Launcher.this);
                showCreditsDialog();
            }
        });

        railStatusText = new TextView(this);
        railStatusText.setTypeface(OT2Theme.monoBold());
        railStatusText.setTextSize(10.2f);
        railStatusText.setTextColor(OT2Theme.TEXT_MUTED);
        railStatusText.setSingleLine(true);
        railStatusText.setEllipsize(TextUtils.TruncateAt.END);
        railFooter.addView(railStatusText);

        TextView railCreditText = new TextView(this);
        railCreditText.setText("By Chakeyy/xgHinata \u2022 TC1: Angga Yuu");
        railCreditText.setTypeface(OT2Theme.bodyRegular());
        railCreditText.setTextSize(9.5f);
        railCreditText.setTextColor(OT2Theme.TEXT_MUTED);
        railCreditText.setAlpha(0.78f);
        railCreditText.setSingleLine(true);
        railCreditText.setEllipsize(TextUtils.TruncateAt.END);
        railCreditText.setPadding(0, dp(2), 0, 0);
        railFooter.addView(railCreditText);

        rail.addView(railFooter);

        return rail;
    }

    private View buildPlayPanel() {
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.setClipChildren(false);

        // Top-right clickable Spec Badges
        LinearLayout specBar = new LinearLayout(this);
        specBar.setOrientation(LinearLayout.HORIZONTAL);
        specBar.setGravity(Gravity.END | Gravity.CENTER_VERTICAL);
        specBar.setClipChildren(false);

        specRes = addSpecBadge(specBar, "RES", "720P", true, TAB_DISPLAY, 0);
        specFps = addSpecBadge(specBar, "FPS", "30", false, TAB_PERFORMANCE, 0);
        specGfx = addSpecBadge(specBar, "GFX", "LOW", false, TAB_PERFORMANCE, 0);
        specSharp = addSpecBadge(specBar, t("NIT", "SHARP"), "MED", false, TAB_DISPLAY, 1);
        addSpecBadge(specBar, "LOGS", t("VER", "EXPORT"), false, TAB_FILES, 2);
        panel.addView(specBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Open breathing center + whole empty PLAY stage is interactive for the Sea Chart & Real Compass!
        final int[] locSrc = new int[2];
        final int[] locBg = new int[2];
        View.OnTouchListener chartTouch = new View.OnTouchListener() {
            @Override
            public boolean onTouch(View v, MotionEvent e) {
                if (bgView == null) return false;
                v.getLocationOnScreen(locSrc);
                bgView.getLocationOnScreen(locBg);
                MotionEvent copy = MotionEvent.obtain(e);
                copy.offsetLocation(locSrc[0] - locBg[0], locSrc[1] - locBg[1]);
                bgView.handleChartTouch(copy);
                copy.recycle();
                return true;
            }
        };
        panel.setOnTouchListener(chartTouch);

        View spacer = new View(this);
        spacer.setOnTouchListener(chartTouch);
        panel.addView(spacer, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // First-time setup 4-step progress strip (automatically hidden once ready!)
        setupChecklistBar = new OT2Views.SetupChecklistBar(this);
        setupChecklistBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams scLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(28));
        scLp.bottomMargin = dp(8);
        panel.addView(setupChecklistBar, scLp);

        // Bottom Launch Bar: setup alert card (hidden once ready!) beside Hero PLAY plaque
        LinearLayout bottomRow = new LinearLayout(this);
        bottomRow.setOrientation(LinearLayout.HORIZONTAL);
        bottomRow.setGravity(Gravity.END | Gravity.CENTER_VERTICAL);
        bottomRow.setClipChildren(false);
        bottomRow.setOnTouchListener(chartTouch);

        heroStatusCard = new OT2Views.RowCardLayout(this, true);
        heroStatusCard.setOrientation(LinearLayout.VERTICAL);
        heroStatusCard.setGravity(Gravity.CENTER_VERTICAL);

        heroStatusTitle = new TextView(this);
        heroStatusTitle.setTypeface(OT2Theme.serifBold());
        heroStatusTitle.setTextSize(12.5f);
        heroStatusTitle.setLetterSpacing(0.10f);
        heroStatusTitle.setSingleLine(true);
        heroStatusTitle.setTextColor(OT2Theme.IVORY);
        heroStatusCard.addView(heroStatusTitle);

        heroStatusBody = new TextView(this);
        heroStatusBody.setTypeface(OT2Theme.bodyRegular());
        heroStatusBody.setTextSize(11.5f);
        heroStatusBody.setTextColor(OT2Theme.TEXT_MUTED);
        heroStatusBody.setSingleLine(true);
        heroStatusBody.setEllipsize(TextUtils.TruncateAt.MIDDLE);
        heroStatusCard.addView(heroStatusBody);

        LinearLayout.LayoutParams stLp = new LinearLayout.LayoutParams(0, dp(56), 1f);
        stLp.rightMargin = dp(10);
        bottomRow.addView(heroStatusCard, stLp);

        heroPlay = new OT2Views.ActionButton(this, t("JUGAR  ▶", "PLAY  ▶"), true, 56);
        heroPlay.enableHeroSheen(true);
        heroPlay.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) { onPlayClicked(); }
        });
        bottomRow.addView(heroPlay, new LinearLayout.LayoutParams(dp(218), dp(56)));

        panel.addView(bottomRow, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        return panel;
    }

    private OT2Views.SpecBadge addSpecBadge(LinearLayout bar, String key, String val, boolean accent,
                                            final int targetTab, final int targetSubTab) {
        OT2Views.SpecBadge b = new OT2Views.SpecBadge(this, key, val, accent);
        b.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) { selectTab(targetTab, targetSubTab, true); }
        });
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, dp(27));
        lp.leftMargin = dp(6);
        bar.addView(b, lp);
        return b;
    }

    private void addHeaderWithSubTabs(LinearLayout col, final int tab, String title, String[] subLabels) {
        FrameLayout headerRow = new FrameLayout(this);
        headerRow.setClipChildren(false);
        headerRow.setClipToPadding(false);

        OT2Views.SectionHeaderView hdr = new OT2Views.SectionHeaderView(this, title);
        headerRow.addView(hdr, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(40)));

        OT2Views.SubTabBar bar = new OT2Views.SubTabBar(this, subLabels, 0, new OT2Views.SubTabBar.OnSubTabListener() {
            @Override
            public void onPick(int index) {
                selectSubTab(tab, index, true);
            }
        });
        subTabBars[tab] = bar;
        subTabCount[tab] = subLabels.length;
        activeSubTab[tab] = 0;
        FrameLayout.LayoutParams bLp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, dp(30), Gravity.END | Gravity.CENTER_VERTICAL);
        bLp.bottomMargin = dp(4);
        headerRow.addView(bar, bLp);

        LinearLayout.LayoutParams hLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(40));
        hLp.bottomMargin = dp(6);
        col.addView(headerRow, hLp);
    }

    private void tagSubTabFrom(LinearLayout list, int startIndex, int subIdx) {
        for (int i = startIndex; i < list.getChildCount(); i++) {
            rowSubTabs.put(list.getChildAt(i), subIdx);
        }
    }

    private LinearLayout createSettingsScroll(LinearLayout col, int tab) {
        ScrollView scroll = new ScrollView(this);
        scroll.setOverScrollMode(View.OVER_SCROLL_NEVER);
        scroll.setVerticalFadingEdgeEnabled(true);
        scroll.setFadingEdgeLength(dp(12));

        // Single unified smoky-charcoal OT2 settings sheet (replaces stacked AI-y cards!)
        OT2Views.SettingsSheetLayout sheet = new OT2Views.SettingsSheetLayout(this);
        tabLists[tab] = sheet;
        tabScrolls[tab] = scroll;
        scroll.addView(sheet, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        col.addView(scroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        return sheet;
    }

    private View buildDisplayPanel() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        addHeaderWithSubTabs(col, TAB_DISPLAY, t("PANTALLA", "DISPLAY"),
                new String[] {t("PANTALLA", "SCREEN"), t("CLARIDAD", "CLARITY")});
        LinearLayout list = createSettingsScroll(col, TAB_DISPLAY);

        for (Option o : options) {
            if (o.tab != TAB_DISPLAY) continue;
            int before = list.getChildCount();
            addOptionRow(list, o);
            tagSubTabFrom(list, before, o.subTab);
        }
        applySubTabVisibility(TAB_DISPLAY, 0);
        return col;
    }

    private View buildPerformancePanel() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        addHeaderWithSubTabs(col, TAB_PERFORMANCE, t("RENDIMIENTO", "PERFORMANCE"),
                new String[] {t("VELOCIDAD", "SPEED"), t("EFECTOS", "EFFECTS")});
        LinearLayout list = createSettingsScroll(col, TAB_PERFORMANCE);

        // Sub 0: Speed (Quick Performance Profiles at top + core speed options)
        int speedStart = list.getChildCount();
        quickPresetSeg = addCustomSegRow(list,
                t("Perfil rápido", "Quick Profile"),
                t("Aplica ajustes recomendados de un toque (puedes afinar abajo)",
                        "One-tap recommended setup (you can still fine-tune below)"),
                new String[] {t("30 FPS FLUIDO", "SMOOTH 30"), t("EQUILIBRADO", "BALANCED"), t("ORIGINAL", "ORIGINAL")},
                0, false,
                new OT2Views.SegmentedControl.OnPickListener() {
                    @Override
                    public void onPick(int index) { applyQuickProfile(index); }
                });
        tagSubTabFrom(list, speedStart, 0);

        for (Option o : options) {
            if (o.tab != TAB_PERFORMANCE || o.subTab != 0) continue;
            int before = list.getChildCount();
            addOptionRow(list, o);
            tagSubTabFrom(list, before, 0);
        }

        // Sub 1: Effects (Reset to Auto + Shadows + 8 UE4 Auto/On/Off overrides with live Auto readouts)
        int fxStart = list.getChildCount();
        effectsResetSub = addActionRow(list,
                t("Ajuste automático de efectos", "Automatic Effect Tuning"),
                t("Auto elige lo mejor para tu móvil.", "Auto picks the best settings for your phone."),
                t("RESTABLECER AUTO", "RESET TO AUTO"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { resetEffectsToAuto(); }
                }, null, null, true);

        Option shadowsOpt = findOption("NX_SHADOWS");
        if (shadowsOpt != null) addOptionRow(list, shadowsOpt);
        for (CompoundEffect ce : compoundEffects) {
            addCompoundRow(list, ce);
        }
        for (Option o : options) {
            if (o.tab != TAB_PERFORMANCE || o.subTab != 1 || "NX_SHADOWS".equals(o.key)) continue;
            addOptionRow(list, o);
        }
        tagSubTabFrom(list, fxStart, 1);

        applySubTabVisibility(TAB_PERFORMANCE, 0);
        return col;
    }

    private View buildControlsPanel() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        addHeaderWithSubTabs(col, TAB_CONTROLS, t("CONTROLES", "CONTROLS"),
                new String[] {t("TÁCTIL", "TOUCH"), t("MANDO", "GAMEPAD")});
        LinearLayout list = createSettingsScroll(col, TAB_CONTROLS);

        int touchStart = list.getChildCount();
        Option touchShow = findOption("NX_TOUCH_SHOW");
        if (touchShow != null) addOptionRow(list, touchShow);

        addActionRow(list,
                t("Colocar botones táctiles", "Edit Button Layout"),
                t("Arrastra y ajusta la posición de cada botón en pantalla",
                        "Drag and place touch buttons right on screen"),
                t("EDITAR", "EDIT LAYOUT"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) {
                        if (!hasAccess()) { askAccess(); return; }
                        save();
                        startActivity(new Intent(Launcher.this, ControlsEditor.class));
                    }
                }, null, null, true);
        tagSubTabFrom(list, touchStart, 0);

        for (Option o : options) {
            if (o.tab != TAB_CONTROLS || "NX_TOUCH_SHOW".equals(o.key)) continue;
            int before = list.getChildCount();
            addOptionRow(list, o);
            tagSubTabFrom(list, before, o.subTab);
        }
        applySubTabVisibility(TAB_CONTROLS, 0);
        return col;
    }

    private View buildFilesPanel() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        addHeaderWithSubTabs(col, TAB_FILES, t("ARCHIVOS", "FILES"),
                new String[] {t("DATOS", "DATA"), t("APARIENCIA", "APPEARANCE"),
                        t("REGISTROS", "LOGS"), t("ACERCA DE", "ABOUT")});
        LinearLayout list = createSettingsScroll(col, TAB_FILES);

        // Sub 0: Data
        int dataStart = list.getChildCount();
        gameSub = addActionRow(list,
                t("Archivo del juego (.nsp / .xci)", "Game File (.nsp / .xci)"),
                t("Octopath Traveler base", "Octopath Traveler base game"),
                t("ELEGIR", "CHOOSE"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { pick(PICK_GAME, "*/*", false); }
                }, null, null, false);

        keysSub = addActionRow(list,
                t("Claves de consola (prod.keys)", "Console Keys (prod.keys)"),
                t("Necesarias para abrir archivos .nsp / .xci", "Required to open .nsp / .xci files"),
                t("ELEGIR", "CHOOSE"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { pick(PICK_KEYS, "*/*", true); }
                }, null, null, false);

        prepareSub = addActionRow(list,
                t("Caché de shaders", "Shader Cache"),
                t("Se prepara una sola vez para evitar parones", "Prepared once to avoid in-game stutter"),
                t("PREPARAR", "PREPARE"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) {
                        if (!hasAccess()) { askAccess(); return; }
                        if (gameUri() == null || !gameReadable()) { pick(PICK_GAME, "*/*", false); return; }
                        if (!hasKeys()) { pick(PICK_KEYS, "*/*", true); return; }
                        prepare();
                    }
                }, null, null, false);

        addActionRow(list,
                t("Partidas guardadas", "Save Data"),
                t("Importa ZIP/carpeta (JKSV, Checkpoint) o exporta copia a Descargas",
                        "Import ZIP/folder (JKSV, Checkpoint) or export backup to Download"),
                t("IMPORTAR", "IMPORT"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) {
                        if (!hasAccess()) { askAccess(); return; }
                        askImport();
                    }
                },
                t("EXPORTAR", "EXPORT"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) {
                        if (!hasAccess()) { askAccess(); return; }
                        exportSaves();
                    }
                }, false);

        driverSub = addActionRow(list,
                t("Driver de GPU personalizado", "Custom GPU Driver"),
                t("Driver del sistema", "System driver"),
                t("IMPORTAR", "IMPORT"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { pick(PICK_DRIVER, "*/*", false); }
                },
                t("QUITAR", "REMOVE"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { confirmRemoveDriver(); }
                }, false);
        tagSubTabFrom(list, dataStart, 0);

        // Sub 1: Appearance (auto-lifts scrim so wallpaper dim previews LIVE!)
        int appStart = list.getChildCount();
        wpSub = addActionRow(list,
                t("Fondo del lanzador", "Launcher Wallpaper"),
                t("Usando carta náutica y brújula real", "Using default Sea Chart & Real Compass"),
                t("ELEGIR", "CHOOSE"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { pick(PICK_WALLPAPER, "image/*", false); }
                },
                t("RESTAURAR", "RESET"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { confirmResetWallpaper(); }
                }, false);

        wpMotionSeg = addCustomSegRow(list,
                t("Movimiento del fondo", "Wallpaper Motion"),
                t("Vivo activa brújula real y tacto; Estático ahorra batería",
                        "Live enables real compass & touch; Static saves battery"),
                new String[] {t("ESTÁTICO", "STATIC"), t("VIVO", "LIVE")},
                animatedDefaultWallpaper() ? 1 : 0, false,
                new OT2Views.SegmentedControl.OnPickListener() {
                    @Override
                    public void onPick(int index) { setAnimatedDefaultWallpaper(index == 1); }
                });
        wpMotionRow = (View) wpMotionSeg.getParent();

        wpDimSeg = addCustomSegRow(list,
                t("Oscurecer fondo personalizado", "Wallpaper Dim"),
                t("Vista previa en vivo detrás de esta lista",
                        "Live preview behind this list as you adjust darkness"),
                new String[] {t("SUAVE", "LIGHT"), t("MEDIO", "MED"), t("OSCURO", "DARK")},
                wallpaperDim(), false,
                new OT2Views.SegmentedControl.OnPickListener() {
                    @Override
                    public void onPick(int index) { setWallpaperDim(index); }
                });
        wpDimRow = (View) wpDimSeg.getParent();

        sfxSeg = addCustomSegRow(list,
                t("Sonidos del lanzador", "Launcher Sounds"),
                t("Sonidos suaves al cambiar pestañas y pulsar Jugar",
                        "Soft menu chimes when switching tabs and tapping Play"),
                new String[] {t("NO", "OFF"), t("SÍ", "ON")},
                launcherSfxEnabled() ? 1 : 0, false,
                new OT2Views.SegmentedControl.OnPickListener() {
                    @Override
                    public void onPick(int index) { setLauncherSfxEnabled(index == 1); }
                });

        hapticsSeg = addCustomSegRow(list,
                t("Vibración del lanzador", "Launcher Vibration"),
                t("Respuesta táctil suave al tocar pestañas y botones",
                        "Light tactile vibration on tabs, toggles, and Play"),
                new String[] {t("NO", "OFF"), t("SÍ", "ON")},
                launcherHapticsEnabled() ? 1 : 0, false,
                new OT2Views.SegmentedControl.OnPickListener() {
                    @Override
                    public void onPick(int index) { setLauncherHapticsEnabled(index == 1); }
                });

        addActionRow(list,
                t("Icono de acceso directo", "Home Screen Shortcut Icon"),
                t("Crea un acceso directo en tu pantalla de inicio con tu propia imagen",
                        "Pin a custom picture shortcut on your phone's home screen"),
                t("ELEGIR IMAGEN", "CHOOSE IMAGE"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { pick(PICK_ICON, "image/*", false); }
                }, null, null, false);
        tagSubTabFrom(list, appStart, 1);

        // Sub 2: Logs
        int logStart = list.getChildCount();
        for (Option o : options) {
            if (o.tab != TAB_FILES || o.subTab != 2) continue;
            addOptionRow(list, o);
        }
        addActionRow(list,
                t("Exportar registros", "Export Debug Logs"),
                t("Guarda logcat y nx.log en Descargas/octopath1-log.txt",
                        "Saves logcat and nx.log to Download/octopath1-log.txt"),
                t("EXPORTAR", "EXPORT"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { exportLogs(); }
                }, null, null, true);
        tagSubTabFrom(list, logStart, 2);

        // Sub 3: About & Credits
        int aboutStart = list.getChildCount();
        addActionRow(list,
                "Solistia-Android  " + buildVersionStamp(),
                "By Chakeyy/xgHinata \u2022 Octopath Traveler (1): Angga Yuu",
                t("CRÉDITOS", "CREDITS"),
                new View.OnClickListener() {
                    @Override
                    public void onClick(View v) { showCreditsDialog(); }
                }, null, null, false);
        addInfoRow(list,
                "Chakeyy",
                t("Optimización, correcciones de renderizado UE4/NVN, CAS 5-tap, lanzador y mantenimiento",
                        "Optimization, UE4/NVN rendering fixes, 5-tap CAS, launcher overhaul & maintenance"));
        addInfoRow(list,
                "Angga Yuu",
                t("Adaptación para Octopath Traveler (1) (base de Solistia-Android)",
                        "Octopath Traveler (1) adaptation (based on Solistia-Android)"));
        addInfoRow(list,
                "xg-hinata",
                t("Arranque inicial del motor de Octopath Traveler y correcciones tempranas antes del traspaso",
                        "Initial Octopath Traveler engine bring-up & early fixes prior to handoff"));
        addInfoRow(list,
                "Brandon04Gonzalez & BelmanteGu",
                t("Base del cargador NCE ARM64, importador NSP/XCI y runtime Horizon/NVN-over-Vulkan (MIT)",
                        "ARM64 NCE loader base, NSP/XCI importer & Horizon/NVN-over-Vulkan runtime (MIT)"));
        addInfoRow(list,
                "Ryujinx / Ryubing & libadrenotools",
                t("Traductor de shaders Maxwell a SPIR-V (.NET NativeAOT) y carga de controladores Vulkan",
                        "Maxwell-to-SPIR-V shader translator (.NET NativeAOT) & custom Vulkan driver loader"));
        tagSubTabFrom(list, aboutStart, 3);

        applySubTabVisibility(TAB_FILES, 0);
        return col;
    }

    // ---- Row Builders (with Tap-Anywhere Touch QoL) ----

    private LinearLayout createTextColumn(String title, String desc) {
        LinearLayout textCol = new LinearLayout(this);
        textCol.setOrientation(LinearLayout.VERTICAL);
        textCol.setPadding(dp(2), 0, dp(12), 0);

        TextView tvTitle = new TextView(this);
        tvTitle.setText(title);
        tvTitle.setTypeface(OT2Theme.labelMedium());
        tvTitle.setTextSize(14f);
        tvTitle.setTextColor(OT2Theme.IVORY);
        textCol.addView(tvTitle);

        TextView tvDesc = new TextView(this);
        tvDesc.setText(desc);
        tvDesc.setTypeface(OT2Theme.bodyRegular());
        tvDesc.setTextSize(11.3f);
        tvDesc.setTextColor(OT2Theme.TEXT_MUTED);
        tvDesc.setTag("subtitle");
        textCol.addView(tvDesc);
        return textCol;
    }

    private void addOptionRow(LinearLayout parent, final Option o) {
        OT2Views.RowCardLayout row = new OT2Views.RowCardLayout(this, false);
        LinearLayout textCol = createTextColumn(t(o.es, o.en), t(o.descEs, o.descEn));
        o.descView = textCol.findViewWithTag("subtitle");
        row.addView(textCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        if (o.modal) {
            final OT2Views.ActionButton btn = new OT2Views.ActionButton(this, label(o) + " ▾", false, 32);
            View.OnClickListener openPicker = new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    if (!btn.isEnabled()) return;
                    OT2Views.showPickerDialog(Launcher.this, t(o.es, o.en), labelsOf(o), o.pick,
                            new OT2Views.SegmentedControl.OnPickListener() {
                                @Override
                                public void onPick(int index) {
                                    o.pick = index;
                                    save();
                                    syncOptionViews();
                                }
                            });
                }
            };
            btn.setOnClickListener(openPicker);
            // Tap anywhere on a modal row to open the picker!
            row.setOnClickListener(openPicker);
            row.addView(btn, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(32)));
            o.modalBtn = btn;
        } else {
            final OT2Views.SegmentedControl seg = new OT2Views.SegmentedControl(
                    this, labelsOf(o), o.pick, o.omitWhenZero,
                    new OT2Views.SegmentedControl.OnPickListener() {
                        @Override
                        public void onPick(int index) {
                            o.pick = index;
                            save();
                            syncOptionViews();
                        }
                    });
            row.addView(seg, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(32)));
            o.segView = seg;

            // Tap anywhere on a 2-option toggle row to flip cleanly!
            if (o.values.length == 2) {
                row.setOnClickListener(new View.OnClickListener() {
                    @Override
                    public void onClick(View v) {
                        if (seg.isEnabled()) seg.cycle();
                    }
                });
            }
        }

        o.rowView = row;
        parent.addView(row, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
    }

    private void addCompoundRow(LinearLayout parent, final CompoundEffect ce) {
        OT2Views.RowCardLayout row = new OT2Views.RowCardLayout(this, false);
        LinearLayout textCol = createTextColumn(t(ce.es, ce.en), t(ce.descEs, ce.descEn));
        ce.descView = textCol.findViewWithTag("subtitle");
        row.addView(textCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        OT2Views.SegmentedControl seg = new OT2Views.SegmentedControl(this, labelsOf(ce), ce.pick, true,
                new OT2Views.SegmentedControl.OnPickListener() {
                    @Override
                    public void onPick(int index) {
                        ce.pick = index;
                        save();
                        syncOptionViews();
                    }
                });
        row.addView(seg, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(32)));
        ce.segView = seg;
        ce.rowView = row;

        parent.addView(row, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
    }

    private OT2Views.SegmentedControl addCustomSegRow(LinearLayout parent, String title, String desc,
                                                      String[] labels, int initial, boolean autoZero,
                                                      OT2Views.SegmentedControl.OnPickListener listener) {
        OT2Views.RowCardLayout row = new OT2Views.RowCardLayout(this, false);
        row.addView(createTextColumn(title, desc),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        final OT2Views.SegmentedControl seg = new OT2Views.SegmentedControl(this, labels, initial, autoZero, listener);
        row.addView(seg, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(32)));
        if (labels.length == 2) {
            row.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    if (seg.isEnabled()) seg.cycle();
                }
            });
        }
        parent.addView(row, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        return seg;
    }

    private TextView addActionRow(LinearLayout parent, String title, String desc,
                                  String btn1Label, View.OnClickListener click1,
                                  String btn2Label, View.OnClickListener click2, boolean accent) {
        OT2Views.RowCardLayout row = new OT2Views.RowCardLayout(this, false);
        LinearLayout textCol = createTextColumn(title, desc);
        TextView sub = textCol.findViewWithTag("subtitle");
        row.addView(textCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        OT2Views.ActionButton b1 = new OT2Views.ActionButton(this, btn1Label, false, 32);
        b1.setAccentStyle(accent);
        b1.setOnClickListener(click1);
        row.addView(b1, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(32)));

        if (btn2Label != null && click2 != null) {
            OT2Views.ActionButton b2 = new OT2Views.ActionButton(this, btn2Label, false, 32);
            b2.setOnClickListener(click2);
            LinearLayout.LayoutParams lp2 = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, dp(32));
            lp2.leftMargin = dp(8);
            row.addView(b2, lp2);
        } else {
            // Single-action row: tapping anywhere on the row triggers it!
            row.setOnClickListener(click1);
        }

        parent.addView(row, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        return sub;
    }

    private void addInfoRow(LinearLayout parent, String title, String desc) {
        OT2Views.RowCardLayout row = new OT2Views.RowCardLayout(this, false);
        row.addView(createTextColumn(title, desc),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        parent.addView(row, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
    }

    private void showCreditsDialog() {
        String title = "SOLISTIA-ANDROID  " + buildVersionStamp();
        String msg = "By Chakeyy/xgHinata\nOctopath Traveler (1) port: Angga Yuu\n\n"
                + t("Chakeyy - Optimización, correcciones UE4/NVN, CAS 5-tap, rediseño del lanzador y mantenimiento.\n"
                        + "Angga Yuu - Adaptación para Octopath Traveler (1).\n"
                        + "xg-hinata - Arranque inicial del motor y correcciones tempranas (traspasado a Chakeyy).\n\n"
                        + "Base: Brandon04Gonzalez, BelmanteGu, Ryujinx/Ryubing y libadrenotools (MIT).\n"
                        + "Solo motor. No se incluyen archivos ni claves del juego.",
                    "Chakeyy - Optimization, UE4/NVN rendering fixes, 5-tap CAS, launcher overhaul & maintenance.\n"
                        + "Angga Yuu - Octopath Traveler (1) adaptation.\n"
                        + "xg-hinata - Initial engine bring-up & early fixes (handed over to Chakeyy).\n\n"
                        + "Upstream: Brandon04Gonzalez, BelmanteGu, Ryujinx/Ryubing & libadrenotools (MIT).\n"
                        + "Engine only. No game files or keys included.");
        OT2Views.showMessageDialog(this, title, msg, t("CERRAR", "CLOSE"), null, null, null, null);
    }

    // ---- Quick Performance Profiles ----

    private void setOptValue(String key, String val) {
        Option o = findOption(key);
        if (o == null) return;
        for (int k = 0; k < o.values.length; k++) {
            if (o.values[k].equals(val)) {
                o.pick = k;
                return;
            }
        }
    }

    private void applyQuickProfile(int idx) {
        // Reset all 8 UE4 per-effect overrides to Auto so Graphics preset cleanly applies
        for (Option o : options) {
            if (o.omitWhenZero) o.pick = 0;
        }
        for (CompoundEffect ce : compoundEffects) {
            ce.pick = 0;
        }
        setOptValue("RESOLUTION", "720p");
        setOptValue("NX_FPS_CAP", "30");
        setOptValue("NX_SHADOWS", "1");
        setOptValue("NX_REPLAY_THREAD", "1");
        setOptValue("NX_ASYNC_PIPELINES", "2");

        if (idx == 0) {
            // Smooth 30 fps
            setOptValue("GRAPHICS", "low");
            setOptValue("NX_MALI_CAS", "2");
            setOptValue("NX_SKIP_FXAA", "1");
            setOptValue("NX_LOD_BIAS", "0");
            Toast.makeText(this, t("Perfil 30 FPS fluido aplicado", "Smooth 30 fps profile applied"),
                    Toast.LENGTH_SHORT).show();
        } else if (idx == 1) {
            // Balanced
            setOptValue("GRAPHICS", "medium");
            setOptValue("NX_MALI_CAS", "2");
            setOptValue("NX_SKIP_FXAA", "1");
            setOptValue("NX_LOD_BIAS", "0");
            Toast.makeText(this, t("Perfil Equilibrado aplicado", "Balanced profile applied"),
                    Toast.LENGTH_SHORT).show();
        } else {
            // Original Switch
            setOptValue("GRAPHICS", "high");
            setOptValue("NX_MALI_CAS", "0");
            setOptValue("NX_SKIP_FXAA", "0");
            setOptValue("NX_LOD_BIAS", "0");
            Toast.makeText(this, t("Perfil Original Switch aplicado", "Original Switch profile applied"),
                    Toast.LENGTH_SHORT).show();
        }
        save();
        syncOptionViews();
    }

    // ---- Tab & Sub-Tab Switching ----

    private void applySubTabVisibility(int tab, int subIdx) {
        LinearLayout list = tabLists[tab];
        if (list == null) return;
        for (int i = 0; i < list.getChildCount(); i++) {
            View child = list.getChildAt(i);
            Integer tag = rowSubTabs.get(child);
            if (tag != null) {
                child.setVisibility(tag == subIdx ? View.VISIBLE : View.GONE);
            }
        }
    }

    private void animateVisibleRows(int tab) {
        LinearLayout list = tabLists[tab];
        if (list == null) return;
        int idx = 0;
        for (int i = 0; i < list.getChildCount(); i++) {
            View child = list.getChildAt(i);
            if (child.getVisibility() != View.VISIBLE) continue;
            float targetAlpha = (child.getTag() instanceof Float) ? (Float) child.getTag() : 1f;
            child.animate().cancel();
            child.setAlpha(0f);
            child.setTranslationX(dp(10));
            child.animate()
                    .alpha(targetAlpha)
                    .translationX(0f)
                    .setStartDelay(Math.min(idx, 6) * 20L)
                    .setDuration(135)
                    .setInterpolator(new DecelerateInterpolator())
                    .start();
            idx++;
        }
    }

    private void updateAppearancePreview(boolean animate) {
        if (bgView == null) return;
        boolean preview = (activeTab == TAB_FILES && activeSubTab[TAB_FILES] == 1);
        bgView.setAppearancePreview(preview, animate);
    }

    private void selectSubTab(int tab, int subIdx, boolean animate) {
        if (tab < 0 || tab >= TAB_COUNT) return;
        int count = subTabCount[tab];
        if (count <= 0) return;
        // Full wrap-around modulo
        int wrapped = ((subIdx % count) + count) % count;
        activeSubTab[tab] = wrapped;
        if (subTabBars[tab] != null) subTabBars[tab].setSelectedIndex(wrapped);
        applySubTabVisibility(tab, wrapped);
        updateAppearancePreview(animate);
        if (tabScrolls[tab] != null) tabScrolls[tab].scrollTo(0, 0);
        if (animate) animateVisibleRows(tab);
        focusedRowIdx = 0;
        focusedBtnIdx = 0;
        if (controllerMode) {
            refreshControllerFocus(false);
            updateControllerHints();
        }
    }

    private void selectTab(int idx, boolean animate) {
        selectTab(idx, -1, animate);
    }

    private void selectTab(int idx, int targetSubTab, boolean animate) {
        if (idx < 0 || idx >= TAB_COUNT) return;
        boolean changed = (idx != activeTab);
        activeTab = idx;
        if (animate && changed) {
            OT2Feedback.tab(this);
            if (bgView != null) bgView.nudgeCrest();
        }

        if (targetSubTab >= 0 && subTabCount[idx] > 0) {
            int count = subTabCount[idx];
            int wrapped = ((targetSubTab % count) + count) % count;
            activeSubTab[idx] = wrapped;
            if (subTabBars[idx] != null) subTabBars[idx].setSelectedIndex(wrapped);
            applySubTabVisibility(idx, wrapped);
        }

        for (int i = 0; i < TAB_COUNT; i++) {
            navTabs[i].setActive(i == idx, animate);
            boolean show = (i == idx);
            View panel = tabPanels[i];
            if (show) {
                panel.setVisibility(View.VISIBLE);
                if (tabScrolls[i] != null) tabScrolls[i].scrollTo(0, 0);
                if (animate && tabLists[i] != null) {
                    panel.animate().cancel();
                    panel.setAlpha(1f);
                    panel.setTranslationX(0f);
                    animateVisibleRows(i);
                } else if (animate) {
                    panel.animate().cancel();
                    panel.setAlpha(0f);
                    panel.setTranslationX(dp(12));
                    panel.animate().alpha(1f).translationX(0f)
                            .setDuration(150).setInterpolator(new DecelerateInterpolator()).start();
                } else {
                    panel.setAlpha(1f);
                    panel.setTranslationX(0f);
                }
            } else {
                panel.setVisibility(View.GONE);
            }
        }

        boolean showPinned = (idx != TAB_PLAY);
        if (showPinned) {
            boolean wasHidden = pinnedPlay.getVisibility() != View.VISIBLE;
            pinnedPlay.setVisibility(View.VISIBLE);
            if (animate && wasHidden) {
                pinnedPlay.setAlpha(0f);
                pinnedPlay.setTranslationY(dp(10));
                pinnedPlay.animate().alpha(1f).translationY(0f)
                        .setDuration(140).setInterpolator(new DecelerateInterpolator()).start();
            } else {
                pinnedPlay.setAlpha(1f);
                pinnedPlay.setTranslationY(0f);
            }
        } else {
            pinnedPlay.setVisibility(View.GONE);
        }

        bgView.setSettingsMode(idx != TAB_PLAY, animate);
        updateAppearancePreview(animate);

        focusedRowIdx = 0;
        focusedBtnIdx = 0;
        if (idx == TAB_PLAY) focusZone = ZONE_RAIL;
        if (controllerMode) {
            refreshControllerFocus(false);
            updateControllerHints();
        }
    }

    // ---- 3-Level Console Controller Navigation (Left Rail -> Sub-Tab Bar -> Settings Rows) ----

    private void setControllerMode(boolean active) {
        if (controllerMode == active) return;
        controllerMode = active;
        OT2Views.setControllerModeActive(active);
        if (controllerHintBar != null) {
            controllerHintBar.setVisibility(active ? View.VISIBLE : View.GONE);
        }
        if (active) {
            focusZone = (activeTab == TAB_PLAY) ? ZONE_RAIL : focusZone;
            refreshControllerFocus(true);
            updateControllerHints();
        } else {
            clearControllerFocusVisuals();
        }
    }

    private void clearControllerFocusVisuals() {
        if (heroPlay != null) heroPlay.setControllerFocused(false);
        for (int i = 0; i < TAB_COUNT; i++) {
            if (navTabs[i] != null) navTabs[i].setRailFocused(false);
            if (subTabBars[i] != null) subTabBars[i].setControllerFocused(false);
            LinearLayout list = tabLists[i];
            if (list == null) continue;
            for (int r = 0; r < list.getChildCount(); r++) {
                View child = list.getChildAt(r);
                if (child instanceof OT2Views.RowCardLayout) {
                    OT2Views.RowCardLayout row = (OT2Views.RowCardLayout) child;
                    row.setControllerFocused(false);
                    setRowChildFocusVisuals(row, false, -1);
                }
            }
        }
    }

    private boolean isRowInteractive(OT2Views.RowCardLayout row) {
        if (row.getVisibility() != View.VISIBLE) return false;
        Object tag = row.getTag();
        if (tag instanceof Float && ((Float) tag) < 0.7f) return false;
        if (row.getAlpha() < 0.7f && tag == null) return false;
        for (int i = 0; i < row.getChildCount(); i++) {
            View c = row.getChildAt(i);
            if ((c instanceof OT2Views.SegmentedControl || c instanceof OT2Views.ActionButton) && c.isEnabled()) {
                return true;
            }
        }
        return false;
    }

    private List<OT2Views.RowCardLayout> getInteractiveRows(int tab) {
        List<OT2Views.RowCardLayout> out = new ArrayList<>();
        LinearLayout list = (tab >= 0 && tab < TAB_COUNT) ? tabLists[tab] : null;
        if (list == null) return out;
        for (int i = 0; i < list.getChildCount(); i++) {
            View child = list.getChildAt(i);
            if (child instanceof OT2Views.RowCardLayout && isRowInteractive((OT2Views.RowCardLayout) child)) {
                out.add((OT2Views.RowCardLayout) child);
            }
        }
        return out;
    }

    private OT2Views.SegmentedControl findSegmentedInRow(OT2Views.RowCardLayout row) {
        for (int i = 0; i < row.getChildCount(); i++) {
            View c = row.getChildAt(i);
            if (c instanceof OT2Views.SegmentedControl && c.isEnabled()) return (OT2Views.SegmentedControl) c;
        }
        return null;
    }

    private List<OT2Views.ActionButton> findButtonsInRow(OT2Views.RowCardLayout row) {
        List<OT2Views.ActionButton> out = new ArrayList<>();
        for (int i = 0; i < row.getChildCount(); i++) {
            View c = row.getChildAt(i);
            if (c instanceof OT2Views.ActionButton && c.isEnabled()) out.add((OT2Views.ActionButton) c);
        }
        return out;
    }

    private void setRowChildFocusVisuals(OT2Views.RowCardLayout row, boolean rowFocused, int btnIdx) {
        int seenBtn = 0;
        for (int i = 0; i < row.getChildCount(); i++) {
            View c = row.getChildAt(i);
            if (c instanceof OT2Views.SegmentedControl) {
                ((OT2Views.SegmentedControl) c).setControllerFocused(rowFocused);
            } else if (c instanceof OT2Views.ActionButton) {
                boolean bf = rowFocused && (seenBtn == btnIdx);
                ((OT2Views.ActionButton) c).setControllerFocused(bf);
                seenBtn++;
            }
        }
    }

    private void refreshControllerFocus(boolean scrollIntoView) {
        clearControllerFocusVisuals();
        if (!controllerMode) return;

        if (activeTab == TAB_PLAY) {
            focusZone = ZONE_RAIL;
            if (navTabs[TAB_PLAY] != null) navTabs[TAB_PLAY].setRailFocused(true);
            if (heroPlay != null) heroPlay.setControllerFocused(true);
            return;
        }

        if (focusZone == ZONE_RAIL) {
            if (navTabs[activeTab] != null) navTabs[activeTab].setRailFocused(true);
            return;
        }

        if (focusZone == ZONE_SUBTAB && subTabBars[activeTab] != null && subTabCount[activeTab] > 1) {
            subTabBars[activeTab].setControllerFocused(true);
            return;
        }

        // ZONE_ROWS
        focusZone = ZONE_ROWS;
        List<OT2Views.RowCardLayout> rows = getInteractiveRows(activeTab);
        if (rows.isEmpty()) return;
        if (focusedRowIdx < 0) focusedRowIdx = 0;
        if (focusedRowIdx >= rows.size()) focusedRowIdx = rows.size() - 1;
        final OT2Views.RowCardLayout row = rows.get(focusedRowIdx);
        List<OT2Views.ActionButton> btns = findButtonsInRow(row);
        if (focusedBtnIdx < 0 || focusedBtnIdx >= btns.size()) focusedBtnIdx = 0;
        row.setControllerFocused(true);
        setRowChildFocusVisuals(row, true, focusedBtnIdx);

        if (scrollIntoView && tabScrolls[activeTab] != null) {
            final ScrollView sc = tabScrolls[activeTab];
            sc.post(new Runnable() {
                @Override
                public void run() {
                    int targetY = Math.max(0, row.getTop() - sc.getHeight() / 2 + row.getHeight() / 2);
                    sc.smoothScrollTo(0, targetY);
                }
            });
        }
    }

    private void updateControllerHints() {
        if (controllerHintBar == null) return;
        String okLbl = OT2Views.isXboxGamepadLayout() ? "A" : "B";
        String backLbl = OT2Views.isXboxGamepadLayout() ? "B" : "A";

        if (activeTab == TAB_PLAY) {
            controllerHintBar.setSplitHints(
                    new String[] {okLbl + " / START"},
                    new String[] {t("JUGAR", "PLAY")},
                    new String[] {"▲▼"},
                    new String[] {t("MENÚ", "MENU")});
            return;
        }

        if (focusZone == ZONE_RAIL) {
            controllerHintBar.setSplitHints(
                    new String[] {"▲▼", okLbl + " / ▶"},
                    new String[] {t("MENÚ", "MENU"), t("ENTRAR", "OPEN")},
                    new String[] {backLbl, "START"},
                    new String[] {t("INICIO", "HOME"), t("JUGAR", "PLAY")});
            return;
        }

        if (focusZone == ZONE_SUBTAB) {
            controllerHintBar.setSplitHints(
                    new String[] {"◀▶", "▼ / " + okLbl},
                    new String[] {t("PÁGINA", "PAGE"), t("AJUSTES", "SETTINGS")},
                    new String[] {backLbl, "START"},
                    new String[] {t("MENÚ", "MENU"), t("JUGAR", "PLAY")});
            return;
        }

        // ZONE_ROWS
        List<OT2Views.RowCardLayout> rows = getInteractiveRows(activeTab);
        OT2Views.RowCardLayout row = (!rows.isEmpty() && focusedRowIdx >= 0 && focusedRowIdx < rows.size())
                ? rows.get(focusedRowIdx) : null;
        boolean hasSeg = row != null && findSegmentedInRow(row) != null;
        List<OT2Views.ActionButton> btns = row != null
                ? findButtonsInRow(row) : java.util.Collections.<OT2Views.ActionButton>emptyList();

        String[] rk = new String[] {backLbl, "START"};
        String[] rl = new String[] {t("ATRÁS", "BACK"), t("JUGAR", "PLAY")};

        if (hasSeg) {
            controllerHintBar.setSplitHints(new String[] {"▲▼", "◀▶"},
                    new String[] {t("FILA", "ROW"), t("AJUSTAR", "ADJUST")}, rk, rl);
        } else if (btns.size() > 1) {
            controllerHintBar.setSplitHints(new String[] {"◀▶", okLbl},
                    new String[] {t("BOTÓN", "BTN"), t("OK", "SELECT")}, rk, rl);
        } else {
            controllerHintBar.setSplitHints(new String[] {"▲▼", okLbl},
                    new String[] {t("FILA", "ROW"), t("ABRIR", "OPEN")}, rk, rl);
        }
    }

    private void onControllerVertical(int dir) {
        setControllerMode(true);
        if (focusZone == ZONE_RAIL) {
            int nextTab = (activeTab + dir + TAB_COUNT) % TAB_COUNT;
            selectTab(nextTab, true);
            return;
        }
        if (focusZone == ZONE_SUBTAB) {
            if (dir > 0) {
                // Down drops straight into the settings rows
                focusZone = ZONE_ROWS;
                focusedRowIdx = 0;
                focusedBtnIdx = 0;
                OT2Feedback.tick(this);
                refreshControllerFocus(true);
                updateControllerHints();
            }
            return;
        }
        // ZONE_ROWS
        List<OT2Views.RowCardLayout> rows = getInteractiveRows(activeTab);
        if (rows.isEmpty()) return;
        if (dir < 0 && focusedRowIdx == 0 && subTabCount[activeTab] > 1) {
            // Up from top row climbs smoothly back onto the Sub-Tab Bar!
            focusZone = ZONE_SUBTAB;
            OT2Feedback.tick(this);
            refreshControllerFocus(false);
            updateControllerHints();
            return;
        }
        focusedRowIdx = (focusedRowIdx + dir + rows.size()) % rows.size();
        focusedBtnIdx = 0;
        OT2Feedback.tick(this);
        refreshControllerFocus(true);
        updateControllerHints();
    }

    private void onControllerHorizontal(int dir) {
        setControllerMode(true);
        if (focusZone == ZONE_RAIL) {
            if (dir > 0 && activeTab != TAB_PLAY) {
                enterCurrentTabFromRail();
            }
            return;
        }
        if (focusZone == ZONE_SUBTAB) {
            // Full wrap-around left/right on Sub-Tab Bar!
            if (subTabCount[activeTab] > 1) {
                OT2Feedback.tab(this);
                selectSubTab(activeTab, activeSubTab[activeTab] + dir, true);
            }
            return;
        }
        // ZONE_ROWS
        List<OT2Views.RowCardLayout> rows = getInteractiveRows(activeTab);
        if (rows.isEmpty() || focusedRowIdx >= rows.size()) return;
        OT2Views.RowCardLayout row = rows.get(focusedRowIdx);
        OT2Views.SegmentedControl seg = findSegmentedInRow(row);
        if (seg != null) {
            seg.step(dir); // wraps around automatically!
            return;
        }
        List<OT2Views.ActionButton> btns = findButtonsInRow(row);
        if (btns.size() > 1) {
            focusedBtnIdx = (focusedBtnIdx + dir + btns.size()) % btns.size();
            OT2Feedback.tick(this);
            refreshControllerFocus(false);
        }
    }

    private void enterCurrentTabFromRail() {
        if (activeTab == TAB_PLAY) {
            onPlayClicked();
            return;
        }
        focusZone = (subTabCount[activeTab] > 1) ? ZONE_SUBTAB : ZONE_ROWS;
        focusedRowIdx = 0;
        focusedBtnIdx = 0;
        OT2Feedback.click(this);
        refreshControllerFocus(true);
        updateControllerHints();
    }

    private void fireTriggerOnce(int dir) {
        long now = android.os.SystemClock.uptimeMillis();
        if (now - lastTriggerMs < 180L) return;
        lastTriggerMs = now;
        setControllerMode(true);
        if (activeTab == TAB_PLAY || subTabCount[activeTab] <= 1) return;
        OT2Feedback.tab(this);
        selectSubTab(activeTab, activeSubTab[activeTab] + dir, true); // wraps around!
    }

    private void onControllerConfirm() {
        setControllerMode(true);
        if (focusZone == ZONE_RAIL) {
            enterCurrentTabFromRail();
            return;
        }
        if (focusZone == ZONE_SUBTAB) {
            focusZone = ZONE_ROWS;
            focusedRowIdx = 0;
            focusedBtnIdx = 0;
            OT2Feedback.click(this);
            refreshControllerFocus(true);
            updateControllerHints();
            return;
        }
        // ZONE_ROWS
        List<OT2Views.RowCardLayout> rows = getInteractiveRows(activeTab);
        if (rows.isEmpty() || focusedRowIdx >= rows.size()) return;
        OT2Views.RowCardLayout row = rows.get(focusedRowIdx);
        OT2Views.SegmentedControl seg = findSegmentedInRow(row);
        if (seg != null) {
            seg.cycle();
            return;
        }
        List<OT2Views.ActionButton> btns = findButtonsInRow(row);
        if (!btns.isEmpty()) {
            int bi = Math.max(0, Math.min(btns.size() - 1, focusedBtnIdx));
            btns.get(bi).performClick();
        }
    }

    private void onControllerBack() {
        setControllerMode(true);
        if (focusZone == ZONE_ROWS) {
            OT2Feedback.cancel(this);
            focusZone = (subTabCount[activeTab] > 1) ? ZONE_SUBTAB : ZONE_RAIL;
            refreshControllerFocus(false);
            updateControllerHints();
            return;
        }
        if (focusZone == ZONE_SUBTAB) {
            OT2Feedback.cancel(this);
            focusZone = ZONE_RAIL;
            refreshControllerFocus(false);
            updateControllerHints();
            return;
        }
        if (activeTab != TAB_PLAY) {
            OT2Feedback.cancel(this);
            selectTab(TAB_PLAY, true);
        }
    }

    @Override
    public boolean dispatchTouchEvent(MotionEvent ev) {
        if (ev.getAction() == MotionEvent.ACTION_DOWN && controllerMode) {
            setControllerMode(false);
        }
        return super.dispatchTouchEvent(ev);
    }

    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        int keyCode = event.getKeyCode();
        int action = event.getAction();
        boolean handledKey =
                keyCode == KeyEvent.KEYCODE_BUTTON_L1 || keyCode == KeyEvent.KEYCODE_BUTTON_R1
                || keyCode == KeyEvent.KEYCODE_BUTTON_L2 || keyCode == KeyEvent.KEYCODE_BUTTON_R2
                || keyCode == KeyEvent.KEYCODE_BUTTON_START
                || keyCode == KeyEvent.KEYCODE_DPAD_UP || keyCode == KeyEvent.KEYCODE_DPAD_DOWN
                || keyCode == KeyEvent.KEYCODE_DPAD_LEFT || keyCode == KeyEvent.KEYCODE_DPAD_RIGHT
                || keyCode == KeyEvent.KEYCODE_DPAD_CENTER || keyCode == KeyEvent.KEYCODE_ENTER
                || keyCode == KeyEvent.KEYCODE_BUTTON_A || keyCode == KeyEvent.KEYCODE_BUTTON_B;

        if (!handledKey) return super.dispatchKeyEvent(event);
        if (action == KeyEvent.ACTION_UP) {
            if (keyCode == KeyEvent.KEYCODE_BUTTON_L2) ltDown = false;
            if (keyCode == KeyEvent.KEYCODE_BUTTON_R2) rtDown = false;
            return true;
        }
        if (action != KeyEvent.ACTION_DOWN) return super.dispatchKeyEvent(event);

        boolean allowRepeat = (keyCode == KeyEvent.KEYCODE_DPAD_UP || keyCode == KeyEvent.KEYCODE_DPAD_DOWN
                || keyCode == KeyEvent.KEYCODE_DPAD_LEFT || keyCode == KeyEvent.KEYCODE_DPAD_RIGHT);
        if (!allowRepeat && event.getRepeatCount() > 0) return true;

        if (keyCode == KeyEvent.KEYCODE_BUTTON_L1) {
            setControllerMode(true);
            int next = (activeTab + TAB_COUNT - 1) % TAB_COUNT;
            focusZone = (next == TAB_PLAY) ? ZONE_RAIL : ZONE_SUBTAB;
            selectTab(next, true);
            return true;
        }
        if (keyCode == KeyEvent.KEYCODE_BUTTON_R1) {
            setControllerMode(true);
            int next = (activeTab + 1) % TAB_COUNT;
            focusZone = (next == TAB_PLAY) ? ZONE_RAIL : ZONE_SUBTAB;
            selectTab(next, true);
            return true;
        }
        if (keyCode == KeyEvent.KEYCODE_BUTTON_L2) {
            if (!ltDown) { ltDown = true; fireTriggerOnce(-1); }
            return true;
        }
        if (keyCode == KeyEvent.KEYCODE_BUTTON_R2) {
            if (!rtDown) { rtDown = true; fireTriggerOnce(1); }
            return true;
        }
        if (keyCode == KeyEvent.KEYCODE_BUTTON_START) {
            setControllerMode(true);
            onPlayClicked();
            return true;
        }
        if (keyCode == KeyEvent.KEYCODE_DPAD_UP) { onControllerVertical(-1); return true; }
        if (keyCode == KeyEvent.KEYCODE_DPAD_DOWN) { onControllerVertical(1); return true; }
        if (keyCode == KeyEvent.KEYCODE_DPAD_LEFT) { onControllerHorizontal(-1); return true; }
        if (keyCode == KeyEvent.KEYCODE_DPAD_RIGHT) { onControllerHorizontal(1); return true; }
        if (OT2Views.isConfirmKey(keyCode)) { onControllerConfirm(); return true; }
        if (OT2Views.isBackKey(keyCode)) { onControllerBack(); return true; }
        return true;
    }

    @Override
    public boolean onGenericMotionEvent(MotionEvent event) {
        if ((event.getSource() & InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK
                || (event.getSource() & InputDevice.SOURCE_GAMEPAD) == InputDevice.SOURCE_GAMEPAD) {
            float hatX = event.getAxisValue(MotionEvent.AXIS_HAT_X);
            float hatY = event.getAxisValue(MotionEvent.AXIS_HAT_Y);
            float lx = event.getAxisValue(MotionEvent.AXIS_X);
            float ly = event.getAxisValue(MotionEvent.AXIS_Y);
            float x = Math.abs(hatX) > 0.3f ? hatX : lx;
            float y = Math.abs(hatY) > 0.3f ? hatY : ly;

            int newY = (y > 0.55f) ? 1 : (y < -0.55f) ? -1 : (Math.abs(y) < 0.30f ? 0 : stickDirY);
            int newX = (x > 0.55f) ? 1 : (x < -0.55f) ? -1 : (Math.abs(x) < 0.30f ? 0 : stickDirX);

            if (newY != stickDirY) {
                stickDirY = newY;
                stickRepeatHandler.removeCallbacks(stickRepeatTask);
                if (stickDirY != 0) {
                    onControllerVertical(stickDirY);
                    stickRepeatHandler.postDelayed(stickRepeatTask, 320L);
                }
            }
            if (newX != stickDirX) {
                stickDirX = newX;
                if (stickDirY == 0) {
                    stickRepeatHandler.removeCallbacks(stickRepeatTask);
                    if (stickDirX != 0) {
                        onControllerHorizontal(stickDirX);
                        stickRepeatHandler.postDelayed(stickRepeatTask, 320L);
                    }
                }
            }

            float lt = Math.max(event.getAxisValue(MotionEvent.AXIS_LTRIGGER), event.getAxisValue(MotionEvent.AXIS_BRAKE));
            float rt = Math.max(event.getAxisValue(MotionEvent.AXIS_RTRIGGER), event.getAxisValue(MotionEvent.AXIS_GAS));
            if (lt > 0.55f && !ltDown) { ltDown = true; fireTriggerOnce(-1); }
            else if (lt < 0.20f) { ltDown = false; }
            if (rt > 0.55f && !rtDown) { rtDown = true; fireTriggerOnce(1); }
            else if (rt < 0.20f) { rtDown = false; }

            float rz = event.getAxisValue(MotionEvent.AXIS_RZ);
            if (Math.abs(rz) > 0.22f && activeTab != TAB_PLAY && tabScrolls[activeTab] != null) {
                tabScrolls[activeTab].scrollBy(0, Math.round(rz * dp(18)));
            }
            return true;
        }
        return super.onGenericMotionEvent(event);
    }

    // ---- Launch Action ----

    private void launchGameWithTransition() {
        if (launchingGame) return;
        launchingGame = true;
        OT2Feedback.confirm(this);
        save();
        if (rootFrame == null) {
            startActivity(new Intent(Launcher.this, android.app.NativeActivity.class));
            return;
        }
        if (launchOverlay != null) rootFrame.removeView(launchOverlay);
        launchOverlay = new OT2Views.LaunchOverlayView(this);
        rootFrame.addView(launchOverlay, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        launchOverlay.play(new Runnable() {
            @Override
            public void run() {
                startActivity(new Intent(Launcher.this, android.app.NativeActivity.class));
                overridePendingTransition(0, 0);
            }
        });
    }

    private void onPlayClicked() {
        if (launchingGame) return;
        if (!hasAccess()) {
            askAccess();
            return;
        }
        if (gameUri() != null) {
            if (!gameReadable()) pick(PICK_GAME, "*/*", false);
            else if (!hasKeys()) pick(PICK_KEYS, "*/*", true);
            else if (!prepared()) prepare();
            else if (openGameForRuntime()) launchGameWithTransition();
            else tell(t("No se pudo abrir el juego", "The game could not be opened"), gameName());
            return;
        }
        if (!hasData()) {
            pick(PICK_GAME, "*/*", false);
            return;
        }
        if (wrongBuild() != null) {
            refresh();
            return;
        }
        launchGameWithTransition();
    }

    private void resetEffectsToAuto() {
        for (Option o : options) {
            if (o.omitWhenZero) o.pick = 0;
        }
        for (CompoundEffect ce : compoundEffects) {
            ce.pick = 0;
        }
        save();
        syncOptionViews();
        Toast.makeText(this, t("Efectos visuales restablecidos a Auto", "Visual effects reset to Auto"),
                Toast.LENGTH_SHORT).show();
    }

    // ---- State Sync & Live Auto Effect Explanations ----

    void refresh() {
        load();
        for (Option o : options) {
            if (o.omitWhenZero) o.pick = 0;
            String v = config.get(o.key);
            if ("RESOLUTION".equals(o.key) && v == null) {
                String hh = config.get("NX_HANDHELD");
                if ("0".equals(hh)) v = "1080p";
                else {
                    String r = config.get("resolution");
                    if (r != null && r.contains("360")) v = "360p";
                    else if (r != null && r.contains("480")) v = "480p";
                    else if (r != null && r.contains("540")) v = "540p";
                    else v = "720p";
                }
            }
            if (v != null) {
                for (int k = 0; k < o.values.length; k++) {
                    if (o.values[k].equals(v)) {
                        o.pick = k;
                        break;
                    }
                }
            }
        }

        CompoundEffect sh = findCompound("SHADOW_QUALITY");
        if (sh != null) {
            String low = config.get("NX_MALI_LOW_SHADOWS");
            String scale = config.get("NX_SHADOW_SCALE");
            if (scale != null && parseDoubleSafe(scale) > 1.1) sh.pick = 3;
            else if ("1".equals(low)) sh.pick = 1;
            else if ("0".equals(low)) sh.pick = 2;
            else sh.pick = 0;
        }
        CompoundEffect bl = findCompound("BLOOM_QUALITY");
        if (bl != null) {
            String dis = config.get("NX_DISABLE_BLOOM");
            String fast = config.get("NX_MALI_FAST_BLOOM");
            if ("1".equals(dis)) bl.pick = 3;
            else if ("1".equals(fast)) bl.pick = 2;
            else if ("0".equals(fast)) bl.pick = 1;
            else bl.pick = 0;
        }

        syncOptionViews();
        updateAppearanceUi();
        showDriver();
        updateReadiness();
    }

    static double parseDoubleSafe(String s) {
        try { return Double.parseDouble(s.trim()); } catch (Exception e) { return 0.0; }
    }

    private void syncOptionViews() {
        Option shadows = findOption("NX_SHADOWS");
        boolean shadowsOn = shadows == null || "1".equals(shadows.values[shadows.pick]);
        Option touchShow = findOption("NX_TOUCH_SHOW");
        boolean touchOn = touchShow == null || "1".equals(touchShow.values[touchShow.pick]);
        Option gpLayoutOpt = findOption("NX_GAMEPAD_LAYOUT");
        OT2Views.setXboxGamepadLayout(gpLayoutOpt != null && "1".equals(gpLayoutOpt.values[gpLayoutOpt.pick]));

        Option gfxOpt = findOption("GRAPHICS");
        String gfxVal = (gfxOpt != null) ? gfxOpt.values[gfxOpt.pick] : "low";
        boolean highGfx = "high".equals(gfxVal);
        boolean autoSkipsActive = gpuIsLowEnd && !highGfx;

        int manualOverrides = 0;
        for (Option o : options) {
            if (o.omitWhenZero && o.pick != 0) manualOverrides++;
            if (o.segView != null) o.segView.setSelectedIndex(o.pick);
            if (o.modalBtn != null) o.modalBtn.setText(label(o) + " ▾");

            // Update live Auto explanation on per-effect rows
            if (o.omitWhenZero && o.descView != null) {
                String base = t(o.descEs, o.descEn);
                if (o.pick == 0) {
                    boolean activeInAuto;
                    if ("NX_MALI_HALF_TEX".equals(o.key)) {
                        activeInAuto = gpuIsMali && !highGfx;
                    } else {
                        // Skip keys: when autoSkipsActive is true, effect is Off in Auto
                        activeInAuto = !autoSkipsActive;
                    }
                    String stateLbl = activeInAuto ? t("Sí", "On") : t("No", "Off");
                    o.descView.setText(base + " - " + Lang.f("Auto actual: %s", "Auto now: %s", stateLbl));
                } else {
                    o.descView.setText(base);
                }
            }

            boolean enabled = true;
            if ("NX_TOUCH_HIDE".equals(o.key)
                    || "NX_TOUCH_SIZE".equals(o.key)
                    || "NX_TOUCH_OPACITY".equals(o.key)
                    || "NX_STICK_SENSITIVITY".equals(o.key)
                    || "NX_CAMERA_SENSITIVITY".equals(o.key)) {
                enabled = touchOn;
            }
            if (o.rowView != null) {
                float alpha = enabled ? 1.0f : 0.36f;
                o.rowView.setTag(alpha);
                o.rowView.setAlpha(alpha);
            }
            if (o.segView != null) o.segView.setEnabled(enabled);
            if (o.modalBtn != null) o.modalBtn.setEnabled(enabled);
        }

        for (CompoundEffect ce : compoundEffects) {
            if (ce.pick != 0) manualOverrides++;
            if (ce.segView != null) ce.segView.setSelectedIndex(ce.pick);
            if (ce.descView != null) {
                String base = t(ce.descEs, ce.descEn);
                if (ce.pick == 0) {
                    String autoLbl;
                    if ("SHADOW_QUALITY".equals(ce.id)) {
                        autoLbl = autoSkipsActive ? t("Bajo", "Low") : t("Normal", "Normal");
                    } else {
                        autoLbl = autoSkipsActive ? t("Rápido", "Fast") : t("Alto", "High");
                    }
                    ce.descView.setText(base + " - " + Lang.f("Auto actual: %s", "Auto now: %s", autoLbl));
                } else {
                    ce.descView.setText(base);
                }
            }
            boolean enabled = !"SHADOW_QUALITY".equals(ce.id) || shadowsOn;
            if (ce.rowView != null) {
                float alpha = enabled ? 1.0f : 0.36f;
                ce.rowView.setTag(alpha);
                ce.rowView.setAlpha(alpha);
            }
            if (ce.segView != null) ce.segView.setEnabled(enabled);
        }

        if (quickPresetSeg != null && gfxOpt != null) {
            quickPresetSeg.setSelectedIndex(gfxOpt.pick);
        }

        if (effectsResetSub != null) {
            String gpuSuffix = detectedGpuName.isEmpty() ? "" : (" (" + detectedGpuName + ")");
            if (manualOverrides == 0) {
                effectsResetSub.setText(t("Todos los efectos están en Auto", "All effects are on Auto") + gpuSuffix);
            } else {
                effectsResetSub.setText(Lang.f("%d efecto(s) cambiados manualmente",
                        "%d effect(s) overridden manually", manualOverrides) + gpuSuffix);
            }
        }

        // Update Landing Page spec badges
        Option resOpt = findOption("RESOLUTION");
        Option fpsOpt = findOption("NX_FPS_CAP");
        Option casOpt = findOption("NX_MALI_CAS");
        if (specRes != null && resOpt != null) {
            specRes.setValue(resOpt.values[resOpt.pick].toUpperCase(Locale.ROOT), true);
        }
        if (specFps != null && fpsOpt != null) {
            specFps.setValue(fpsOpt.values[fpsOpt.pick], false);
        }
        if (specGfx != null && gfxOpt != null) {
            specGfx.setValue(t(gfxOpt.labelsEs[gfxOpt.pick], gfxOpt.labelsEn[gfxOpt.pick]), false);
        }
        if (specSharp != null && casOpt != null) {
            specSharp.setValue(t(casOpt.labelsEs[casOpt.pick], casOpt.labelsEn[casOpt.pick]), casOpt.pick > 0);
        }
    }

    private String buildVersionStamp() {
        try {
            String ver = getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
            if (ver != null && !ver.isEmpty()) return "v" + ver;
        } catch (Exception ignored) {
        }
        return "v0.1.0";
    }

    private String cleanReadySummary() {
        String drv = activeDriver();
        String drvLabel = drv.isEmpty()
                ? (detectedGpuName.isEmpty() ? t("Driver del sistema", "System Driver") : detectedGpuName)
                : drv;
        int shaders = cachedShaderCount();
        if (shaders > 0) {
            return "Octopath Traveler - " + drvLabel + " - " + shaders + " shaders";
        }
        return "Octopath Traveler - " + drvLabel;
    }

    private void updateReadiness() {
        String playLabel, title, body;
        boolean warn = false;

        boolean stepAccess = hasAccess();
        boolean stepGame = (gameUri() != null && gameReadable()) || (gameUri() == null && hasData() && wrongBuild() == null);
        boolean stepKeys = (gameUri() == null && hasData()) || hasKeys();
        boolean stepPrep = (gameUri() == null && hasData()) || prepared();

        if (!stepAccess) {
            warn = true;
            title = t("PERMISO NECESARIO", "PERMISSION NEEDED");
            body = t("Necesita acceso a archivos para leer los datos del juego.",
                    "Storage access is needed to read your Octopath Traveler files.");
            playLabel = t("DAR PERMISO", "GRANT ACCESS");
        } else if (gameUri() != null && !gameReadable()) {
            warn = true;
            title = t("ARCHIVO NO LEGIBLE", "GAME FILE MISSING");
            body = Lang.f("No se puede leer %s. Vuelve a elegir el archivo.",
                    "Cannot read %s. Please pick your game file again.", gameName());
            playLabel = t("ELEGIR JUEGO", "CHOOSE GAME");
        } else if (gameUri() != null && !hasKeys()) {
            warn = true;
            title = t("FALTA PROD.KEYS", "MISSING PROD.KEYS");
            body = t("Elige el archivo prod.keys de tu consola para abrir el juego.",
                    "Pick your console's prod.keys file so the launcher can open the game.");
            playLabel = t("ELEGIR KEYS", "CHOOSE KEYS");
        } else if (gameUri() != null && !prepared()) {
            warn = true;
            title = t("PREPARACIÓN PENDIENTE", "ONE-TIME SETUP");
            body = Lang.f("Juego: %s. Falta preparar los shaders (solo una vez).",
                    "Game: %s. Needs one-time shader setup (a few minutes).", gameName());
            playLabel = t("PREPARAR", "PREPARE GAME");
        } else if (gameUri() != null) {
            title = t("LISTO PARA JUGAR", "READY TO PLAY");
            body = cleanReadySummary();
            playLabel = t("JUGAR  ▶", "PLAY  ▶");
        } else if (!hasData()) {
            warn = true;
            title = t("ELIGE TU JUEGO", "CHOOSE YOUR GAME");
            body = t("Selecciona tu archivo .nsp o .xci (Octopath Traveler) y prod.keys.",
                    "Pick your Octopath Traveler .nsp or .xci file and prod.keys.");
            playLabel = t("ELEGIR JUEGO", "CHOOSE GAME");
        } else if (wrongBuild() != null) {
            warn = true;
            title = t("VERSIÓN NO COMPATIBLE", "WRONG GAME VERSION");
            body = Lang.f("Build %s no es Octopath Traveler base.",
                    "Build %s is not base Octopath Traveler.", wrongBuild());
            playLabel = t("REINTENTAR", "CHECK AGAIN");
        } else {
            title = t("LISTO PARA JUGAR", "READY TO PLAY");
            body = cleanReadySummary();
            playLabel = t("JUGAR  ▶", "PLAY  ▶");
        }

        if (setupChecklistBar != null) {
            if (warn) {
                setupChecklistBar.setVisibility(View.VISIBLE);
                setupChecklistBar.setSteps(
                        t("Permiso", "Access"), stepAccess,
                        t("Juego", "Game"), stepGame,
                        t("Claves", "Keys"), stepKeys,
                        t("Shaders", "Prepare"), stepPrep);
            } else {
                setupChecklistBar.setVisibility(View.GONE);
            }
        }

        heroPlay.setText(playLabel);
        heroPlay.setWarningStyle(warn);
        pinnedPlay.setText(playLabel);
        pinnedPlay.setWarningStyle(warn);

        // Hide the bottom status banner once setup is complete so the sea chart / wallpaper stays completely unobstructed
        heroStatusCard.setVisibility(warn ? View.VISIBLE : View.GONE);
        heroStatusCard.setHighlight(warn);
        heroStatusTitle.setTextColor(warn ? OT2Theme.EMBER_WARN : OT2Theme.IVORY);
        heroStatusTitle.setText(title);
        heroStatusBody.setText(body);

        railStatusText.setTextColor(warn ? OT2Theme.EMBER_WARN : OT2Theme.TEXT_MUTED);
        railStatusText.setText(warn ? ("! " + title) : buildVersionStamp());

        if (gameSub != null) {
            gameSub.setText(gameUri() != null ? gameName()
                    : (hasData() ? t("Carpeta de datos lista", "Data folder ready")
                    : t("Ningún archivo elegido", "No game file selected")));
        }
        if (keysSub != null) {
            keysSub.setText(hasKeys() ? t("prod.keys instalado", "prod.keys installed")
                    : t("prod.keys no encontrado", "prod.keys missing"));
        }
        if (prepareSub != null) {
            int shaders = cachedShaderCount();
            prepareSub.setText(stepPrep
                    ? (shaders > 0 ? Lang.f("Listo (%d shaders)", "Ready (%d shaders)", shaders)
                    : t("Listo", "Ready"))
                    : t("Pendiente (solo una vez)", "Pending (one-time setup)"));
        }
    }

    // ---- Dialogs & Activity Results ----

    void tell(String title, String message) {
        OT2Views.showMessageDialog(this, title, message, "OK", null, null, null, null);
    }

    void askImport() {
        OT2Views.showMessageDialog(this,
                t("Importar partidas", "Import Saves"),
                t("Elige un archivo ZIP o una carpeta con partidas de Octopath Traveler (JKSV, Checkpoint o copia exportada). Se guarda copia de seguridad de tus partidas actuales.",
                        "Pick a ZIP file or folder with Octopath Traveler saves (JKSV, Checkpoint, or an exported backup). Your current saves are backed up first."),
                t("ZIP", "ZIP FILE"),
                new Runnable() {
                    @Override
                    public void run() {
                        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                        i.addCategory(Intent.CATEGORY_OPENABLE);
                        i.setType("*/*");
                        i.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {
                                "application/zip", "application/x-zip-compressed", "application/octet-stream"});
                        startActivityForResult(i, PICK_ZIP);
                    }
                },
                t("CARPETA", "FOLDER"),
                new Runnable() {
                    @Override
                    public void run() {
                        startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE), PICK_FOLDER);
                    }
                },
                t("CANCELAR", "CANCEL"));
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == PREPARE) {
            refresh();
            return;
        }
        if (result != RESULT_OK || data == null) return;
        if (request == PICK_KEYS) {
            onKeysPicked(data);
            refresh();
            return;
        }
        if (data.getData() == null) return;
        if (request == PICK_GAME) {
            onGamePicked(data.getData());
            refresh();
            return;
        }
        if (request == PICK_ICON) {
            onIconPicked(data.getData());
            return;
        }
        if (request == PICK_WALLPAPER) {
            onWallpaperPicked(data.getData());
            return;
        }
        if (request == PICK_DRIVER) {
            importDriver(data.getData());
            return;
        }
        try {
            SaveFiles.Result r = request == PICK_ZIP ? SaveFiles.importZip(getContentResolver(), data.getData())
                    : request == PICK_FOLDER ? SaveFiles.importTree(getContentResolver(), data.getData()) : null;
            if (r == null) {
                tell(t("No hay partidas", "No saves found"),
                        t("No se encontraron archivos de partida en el ZIP o carpeta seleccionados.",
                                "No save files were found in the selected ZIP or folder."));
                return;
            }
            String kept = r.backup == null ? "" : Lang.f("\n\nTus partidas anteriores quedaron en user/%s.",
                    "\n\nYour previous saves are in user/%s.", r.backup);
            tell(t("Partidas importadas", "Saves imported"),
                    Lang.f("%d archivo(s) importado(s).", "%d file(s) imported.", r.files) + kept);
        } catch (Exception e) {
            tell(t("No se pudo importar", "Import failed"), String.valueOf(e.getMessage()));
        }
    }

    void exportSaves() {
        try {
            File out = SaveFiles.export();
            if (out != null) {
                android.media.MediaScannerConnection.scanFile(this, new String[] {out.getPath()}, null, null);
            }
            if (out == null) {
                tell(t("No hay partidas", "No saves"), t("Todavía no hay partidas guardadas.", "There are no saves yet."));
            } else {
                tell(t("Partidas exportadas", "Saves exported"),
                        Lang.f("Guardadas en Descargas/%s. Usa Importar para restaurarlas.",
                                "Saved to Download/%s. Use Import to restore.", out.getName()));
            }
        } catch (Exception e) {
            tell(t("No se pudo exportar", "Export failed"), String.valueOf(e.getMessage()));
        }
    }

    void askAccess() {
        if (Build.VERSION.SDK_INT < 30) {
            requestPermissions(new String[] {
                    android.Manifest.permission.READ_EXTERNAL_STORAGE,
                    android.Manifest.permission.WRITE_EXTERNAL_STORAGE
            }, 100);
            return;
        }
        try {
            startActivity(new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    Uri.parse("package:" + getPackageName())));
        } catch (Exception e) {
            startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
        }
    }

    // ---- config.txt persistence ----

    static Map<String, String> readConfig(File f) {
        Map<String, String> out = new LinkedHashMap<>();
        if (!f.canRead()) return out;
        try (BufferedReader r = new BufferedReader(new FileReader(f))) {
            for (String line; (line = r.readLine()) != null; ) {
                line = line.trim();
                int eq = line.indexOf('=');
                if (eq > 0) out.put(line.substring(0, eq), line.substring(eq + 1));
            }
        } catch (Exception ignored) {
        }
        return out;
    }

    static boolean writeConfig(File f, Map<String, String> config) {
        try (FileWriter w = new FileWriter(f)) {
            for (Map.Entry<String, String> e : config.entrySet()) {
                w.write(e.getKey() + "=" + e.getValue() + "\n");
            }
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    void load() {
        config.clear();
        config.putAll(readConfig(new File(dataDir(), "config.txt")));
    }

    void save() {
        if (!hasAccess()) return;
        dataDir().mkdirs();
        if (!dataDir().isDirectory()) return;
        load();
        for (Option o : options) {
            if (o.omitWhenZero && o.pick == 0) {
                config.remove(o.key);
            } else {
                config.put(o.key, o.values[o.pick]);
            }
        }

        CompoundEffect sh = findCompound("SHADOW_QUALITY");
        if (sh != null) {
            if (sh.pick == 0) {
                config.remove("NX_MALI_LOW_SHADOWS");
                config.remove("NX_SHADOW_SCALE");
            } else if (sh.pick == 1) {
                config.put("NX_MALI_LOW_SHADOWS", "1");
                config.remove("NX_SHADOW_SCALE");
            } else if (sh.pick == 2) {
                config.put("NX_MALI_LOW_SHADOWS", "0");
                config.remove("NX_SHADOW_SCALE");
            } else {
                config.put("NX_MALI_LOW_SHADOWS", "0");
                config.put("NX_SHADOW_SCALE", "1.5");
            }
        }
        CompoundEffect bl = findCompound("BLOOM_QUALITY");
        if (bl != null) {
            if (bl.pick == 0) {
                config.remove("NX_DISABLE_BLOOM");
                config.remove("NX_MALI_FAST_BLOOM");
            } else if (bl.pick == 1) {
                config.put("NX_DISABLE_BLOOM", "0");
                config.put("NX_MALI_FAST_BLOOM", "0");
            } else if (bl.pick == 2) {
                config.put("NX_DISABLE_BLOOM", "0");
                config.put("NX_MALI_FAST_BLOOM", "1");
            } else {
                config.put("NX_DISABLE_BLOOM", "1");
                config.remove("NX_MALI_FAST_BLOOM");
            }
        }

        final String res = config.get("RESOLUTION");
        if ("360p".equals(res)) {
            config.put("NX_HANDHELD", "1");
            config.put("resolution", "360p");
            config.put("NX_RENDER_RES", "360p");
            config.put("NX_RES", "360p");
        } else if ("480p".equals(res)) {
            config.put("NX_HANDHELD", "1");
            config.put("resolution", "480p");
            config.put("NX_RENDER_RES", "480p");
            config.put("NX_RES", "480p");
        } else if ("540p".equals(res)) {
            config.put("NX_HANDHELD", "1");
            config.put("resolution", "540p");
            config.put("NX_RENDER_RES", "540p");
            config.put("NX_RES", "540p");
        } else if ("1080p".equals(res)) {
            config.put("NX_HANDHELD", "0");
            config.put("resolution", "1080p");
            config.put("NX_RENDER_RES", "1080p");
            config.put("NX_RES", "1080p");
        } else {
            config.put("NX_HANDHELD", "1");
            config.put("resolution", "720p");
            config.put("NX_RENDER_RES", "720p");
            config.put("NX_RES", "720p");
        }
        for (String k : new String[] {"RENDER_SCALE", "NX_ANISO_MAX"}) config.remove(k);
        writeConfig(new File(dataDir(), "config.txt"), config);
    }

    int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    // ---- Custom GPU Driver ----

    File driverDir() {
        File d = new File(getFilesDir(), "gpu_driver");
        if (!d.exists()) d.mkdirs();
        return d;
    }

    String activeDriver() {
        try (BufferedReader r = new BufferedReader(new FileReader(new File(driverDir(), "active.txt")))) {
            String line = r.readLine();
            return line == null ? "" : line.trim();
        } catch (Exception e) {
            return "";
        }
    }

    void showDriver() {
        if (driverSub == null) return;
        String a = activeDriver();
        if (a.isEmpty()) {
            driverSub.setText(detectedGpuName.isEmpty()
                    ? t("Driver del sistema", "System driver")
                    : (t("Driver del sistema", "System driver") + " (" + detectedGpuName + ")"));
        } else {
            driverSub.setText(a);
        }
    }

    void confirmRemoveDriver() {
        String a = activeDriver();
        if (a.isEmpty()) {
            Toast.makeText(this, t("Ya estás usando el driver del sistema", "Already using system driver"),
                    Toast.LENGTH_SHORT).show();
            return;
        }
        OT2Views.showMessageDialog(this,
                t("Quitar driver personalizado", "Remove Custom Driver"),
                Lang.f("¿Quitar %s y volver al driver del sistema?",
                        "Remove %s and switch back to the system GPU driver?", a),
                t("QUITAR", "REMOVE"),
                new Runnable() {
                    @Override
                    public void run() { removeDriver(); }
                },
                null, null,
                t("CANCELAR", "CANCEL"));
    }

    void removeDriver() {
        File[] files = driverDir().listFiles();
        if (files != null) for (File f : files) f.delete();
        showDriver();
        updateReadiness();
        Toast.makeText(this, t("Driver del sistema restaurado", "System driver restored"), Toast.LENGTH_LONG).show();
    }

    static void copy(InputStream in, File dest) throws java.io.IOException {
        try (OutputStream out = new FileOutputStream(dest)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        }
    }

    void importDriver(Uri uri) {
        try {
            String picked = displayName(uri);
            File dir = driverDir();
            File[] old = dir.listFiles();
            if (old != null) for (File f : old) f.delete();
            String libName = null;
            if (picked.toLowerCase(Locale.ROOT).endsWith(".zip")) {
                String soEntry = null, wanted = null;
                try (java.util.zip.ZipInputStream zin = new java.util.zip.ZipInputStream(getContentResolver().openInputStream(uri))) {
                    java.util.zip.ZipEntry e;
                    while ((e = zin.getNextEntry()) != null) {
                        String base = new File(e.getName()).getName();
                        if (e.isDirectory()) continue;
                        if (base.equals("meta.json")) {
                            java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream();
                            byte[] buf = new byte[8192];
                            int n;
                            while ((n = zin.read(buf)) > 0) bo.write(buf, 0, n);
                            Matcher m = Pattern.compile("\"libraryName\"\\s*:\\s*\"([^\"]+)\"")
                                    .matcher(bo.toString("UTF-8"));
                            if (m.find()) wanted = m.group(1);
                        } else if (base.endsWith(".so")) {
                            copy(zin, new File(dir, base));
                            if (soEntry == null) soEntry = base;
                        }
                    }
                }
                libName = wanted != null && new File(dir, wanted).exists() ? wanted : soEntry;
            } else {
                libName = picked.endsWith(".so") ? picked : picked + ".so";
                try (InputStream in = getContentResolver().openInputStream(uri)) {
                    if (in == null) throw new java.io.IOException("Cannot open selected file");
                    copy(in, new File(dir, libName));
                }
            }
            if (libName == null) throw new java.io.IOException(t("No hay ningún .so dentro", "No .so file inside"));
            try (FileWriter w = new FileWriter(new File(dir, "active.txt"))) {
                w.write(libName + "\n");
            }
            showDriver();
            updateReadiness();
            tell(t("Driver importado", "Driver imported"),
                    Lang.f("%s\n\nCierra el juego por completo y ábrelo otra vez. Para volver al driver del sistema pulsa Quitar.",
                            "%s\n\nClose the game completely and start it again. To return to the system driver tap Remove.",
                            libName));
        } catch (Exception e) {
            tell(t("No se pudo importar el driver", "Driver import failed"), String.valueOf(e.getMessage()));
        }
    }

    // ---- Debug Logs Export ----

    void exportLogs() {
        try {
            File dl = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
            if (!dl.exists()) dl.mkdirs();
            File out = new File(dl, "octopath1-log.txt");
            StringBuilder sb = new StringBuilder();
            sb.append("=== Octopath Traveler Recomp Log Export ===\n");
            sb.append("Device: ").append(Build.MANUFACTURER).append(" ").append(Build.MODEL).append("\n");
            if (!detectedGpuName.isEmpty()) sb.append("GPU: ").append(detectedGpuName).append("\n");
            sb.append("Android: ").append(Build.VERSION.RELEASE).append(" (API ").append(Build.VERSION.SDK_INT).append(")\n");
            sb.append("Date: ").append(new java.util.Date().toString()).append("\n\n");

            try {
                Process p = Runtime.getRuntime().exec(new String[] {"logcat", "-d", "-t", "500"});
                try (BufferedReader br = new BufferedReader(new java.io.InputStreamReader(p.getInputStream()))) {
                    String line;
                    while ((line = br.readLine()) != null) sb.append(line).append("\n");
                }
            } catch (Exception e) {
                sb.append("logcat capture error: ").append(e.getMessage()).append("\n");
            }

            File nxLog = new File(dataDir(), "nx.log");
            if (nxLog.exists()) {
                sb.append("\n=== nx.log ===\n");
                try (BufferedReader br = new BufferedReader(new FileReader(nxLog))) {
                    String line;
                    while ((line = br.readLine()) != null) sb.append(line).append("\n");
                }
            }

            File nxLogPrev = new File(dataDir(), "nx.log.prev");
            if (nxLogPrev.exists()) {
                sb.append("\n=== nx.log.prev ===\n");
                try (BufferedReader br = new BufferedReader(new FileReader(nxLogPrev))) {
                    String line;
                    while ((line = br.readLine()) != null) sb.append(line).append("\n");
                }
            }

            try (FileWriter fw = new FileWriter(out)) {
                fw.write(sb.toString());
            }

            Toast.makeText(this, t("Registros exportados a Download/octopath1-log.txt",
                    "Logs exported to Download/octopath1-log.txt"), Toast.LENGTH_SHORT).show();

            Uri logUri = Uri.parse("content://" + getPackageName() + ".logprovider" + out.getAbsolutePath());
            Intent share = new Intent(Intent.ACTION_SEND);
            share.setType("text/plain");
            share.putExtra(Intent.EXTRA_STREAM, logUri);
            share.putExtra(Intent.EXTRA_SUBJECT, "Octopath Traveler Debug Log");
            share.setClipData(ClipData.newRawUri("Log", logUri));
            share.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(share, t("Compartir archivo de registros", "Share log file")));
        } catch (Exception e) {
            Toast.makeText(this, t("Error al exportar registros: " + e.getMessage(),
                    "Error exporting logs: " + e.getMessage()), Toast.LENGTH_LONG).show();
        }
    }
}
