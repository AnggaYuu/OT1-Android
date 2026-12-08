package io.github.octopath1recomp;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.LinearGradient;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RadialGradient;
import android.graphics.Shader;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.view.Choreographer;
import android.view.Display;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.View;
import android.view.WindowManager;
import android.view.animation.DecelerateInterpolator;

/**
 * Choice A: Interactive Solistia Sea Chart & Real Magnetic Compass + Custom Gallery Wallpaper.
 * - Default Wallpaper: deep ink nautical chart with engraved latitude/longitude arcs, fine rhumb lines,
 *   dotted sea-trade route curves with 8 waypoints, and a real working Mariner's Compass Rose driven by
 *   Android's magnetometer + accelerometer (gimbal-safe in landscape, with rotation-vector fallback).
 * - Interactive on PLAY landing page (only on empty background space):
 *   1. Tap anywhere to plot a temporary dotted bearing course & expanding engraved sonar ring.
 *   2. Hold/drag anywhere and the fine inner needle tracks smoothly toward your fingertip, then glides
 *      back to real magnetic North on release.
 *   3. Switching main tabs gives the outer engraved degree bezel a crisp 45-degree turn.
 * - Custom Wallpaper: center-cropped static image with Light/Med/Dark dim overlay; sensors & frame loop
 *   automatically stop to save battery.
 */
final class OT2BackgroundView extends View implements SensorEventListener, Choreographer.FrameCallback {
    private Bitmap wallpaper;
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint dashPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint bitmapPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Matrix wpMatrix = new Matrix();

    private int cachedW = 0, cachedH = 0;
    private float hubX = 0f, hubY = 0f, compassR = 0f;
    private Shader chartBgShader;
    private Shader hubGlowShader;
    private Shader railVignette;

    // Pre-built engraved sea-chart paths (zero allocation in onDraw)
    private final Path graticulePath = new Path();
    private final Path rhumbPath = new Path();
    private final Path seaRoutesPath = new Path();
    private final Path starLitPath = new Path();
    private final Path starDarkPath = new Path();
    private final Path needlePath = new Path();
    private final Path tmpDiamond = new Path();

    // 8 chart destination waypoints around the sea chart
    private static final float[] WP_X = { 0.34f, 0.48f, 0.85f, 0.90f, 0.81f, 0.44f, 0.31f, 0.76f };
    private static final float[] WP_Y = { 0.22f, 0.16f, 0.19f, 0.44f, 0.76f, 0.82f, 0.56f, 0.68f };
    private static final String[] CARDINALS = { "N", "E", "S", "W" };
    private static final String[] COMPASS_PTS = { "N", "NE", "E", "SE", "S", "SW", "W", "NW" };

    // Sparse fine chart dust motes
    private static final int MOTE_COUNT = 14;
    private final float[] moteX = new float[MOTE_COUNT];
    private final float[] moteY = new float[MOTE_COUNT];
    private final float[] moteSpeed = new float[MOTE_COUNT];
    private final float[] motePhase = new float[MOTE_COUNT];

    private boolean animatedDefault = true;
    private int wallpaperDimLevel = 1; // 0 = light, 1 = med, 2 = dark
    private boolean settingsMode = false;
    private boolean previewMode = false;
    private float scrimAlpha = 0f;
    private ValueAnimator scrimAnim;

    // Real magnetic compass + gyro parallax state
    private SensorManager sensorManager;
    private Sensor rotSensor;
    private Sensor accelSensor;
    private Sensor magSensor;
    private boolean useRotationVector = false;
    private boolean hasRealCompass = false;
    private boolean hostResumed = false;
    private boolean motionRunning = false;

    private final float[] rotMatrix = new float[9];
    private final float[] lastAccel = new float[3];
    private final float[] lastMag = new float[3];
    private boolean hasAccel = false, hasMag = false;
    private boolean hasBaseTilt = false;
    private float baseTiltX = 0f, baseTiltY = 0f;
    private float targetTiltX = 0f, targetTiltY = 0f;
    private float smoothTiltX = 0f, smoothTiltY = 0f;

    // Real magnetic heading (0 = screen-top points North, clockwise positive)
    private float targetHeadingDeg = 0f;
    private float smoothHeadingDeg = 0f;
    private boolean hasHeadingInit = false;

    // Outer degree bezel crisp 45-degree turn on tab switches
    private float bezelTargetDeg = 0f;
    private float bezelSmoothDeg = 0f;

    // Interactive touch state: hold-to-track needle & tap-to-plot bearing ripple
    private boolean touchTracking = false;
    private float touchTargetNeedleDeg = 0f;
    private float smoothNeedleDeg = 0f; // relative to screen-top (0 = up, clockwise+)
    private boolean hasPing = false;
    private float pingX = 0f, pingY = 0f;
    private float pingAge = 0f;
    private int pingBearingDeg = 0;

    private long lastFrameNanos = 0L;
    private float animTime = 0f;

    OT2BackgroundView(Context context) {
        super(context);
        initMotes();
        initSensors(context);
    }

    private void initMotes() {
        long seed = 0x5E4C4A71L;
        for (int i = 0; i < MOTE_COUNT; i++) {
            seed = seed * 6364136223846793005L + 1442695040888963407L;
            moteX[i] = 0.24f + 0.72f * frac(seed >>> 33);
            seed = seed * 6364136223846793005L + 1442695040888963407L;
            moteY[i] = frac(seed >>> 33);
            seed = seed * 6364136223846793005L + 1442695040888963407L;
            moteSpeed[i] = 0.008f + 0.014f * frac(seed >>> 33);
            motePhase[i] = 6.283f * frac((seed >>> 12) & 0xFFFFL);
        }
    }

    private static float frac(long v) {
        return (v & 0xFFFFL) / 65535f;
    }

    private void initSensors(Context context) {
        try {
            sensorManager = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
            if (sensorManager == null) return;
            // Prefer Accelerometer + Magnetometer directly so the Sensor HAL runs hard-iron calibration
            // immediately without holding a stale gyro-dominant yaw offset on cold start.
            accelSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
            magSensor = sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD);
            if (accelSensor != null && magSensor != null) {
                useRotationVector = false;
                hasRealCompass = true;
                return;
            }
            // Fallback: fused TYPE_ROTATION_VECTOR
            rotSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
            if (rotSensor != null) {
                useRotationVector = true;
                hasRealCompass = true;
                return;
            }
            // Final fallback for devices without magnetometer: gyro parallax only
            rotSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR);
            if (rotSensor != null) {
                useRotationVector = true;
                hasRealCompass = false;
            }
        } catch (Exception ignored) {
        }
    }

    void setHostResumed(boolean resumed) {
        this.hostResumed = resumed;
        updateMotionState();
    }

    void setWallpaper(Bitmap bmp) {
        this.wallpaper = bmp;
        updateWallpaperMatrix();
        updateMotionState();
        invalidate();
    }

    void setWallpaperDim(int level) {
        this.wallpaperDimLevel = Math.max(0, Math.min(2, level));
        invalidate();
    }

    void setAnimatedDefault(boolean animated) {
        this.animatedDefault = animated;
        if (!animated) {
            smoothTiltX = 0f;
            smoothTiltY = 0f;
            targetTiltX = 0f;
            targetTiltY = 0f;
            touchTracking = false;
            hasPing = false;
        }
        updateMotionState();
        invalidate();
    }

    void setSettingsMode(boolean inSettings, boolean animate) {
        this.settingsMode = inSettings;
        if (inSettings) touchTracking = false;
        updateScrimTarget(animate);
    }

    void setAppearancePreview(boolean preview, boolean animate) {
        if (this.previewMode == preview) return;
        this.previewMode = preview;
        updateScrimTarget(animate);
    }

    private void updateScrimTarget(boolean animate) {
        float target = (settingsMode && !previewMode) ? 1f : 0f;
        if (scrimAnim != null) scrimAnim.cancel();
        if (animate) {
            scrimAnim = ValueAnimator.ofFloat(scrimAlpha, target);
            scrimAnim.setDuration(200);
            scrimAnim.setInterpolator(new DecelerateInterpolator());
            scrimAnim.addUpdateListener(new ValueAnimator.AnimatorUpdateListener() {
                @Override
                public void onAnimationUpdate(ValueAnimator a) {
                    scrimAlpha = (Float) a.getAnimatedValue();
                    invalidate();
                }
            });
            scrimAnim.start();
        } else {
            scrimAlpha = target;
            invalidate();
        }
    }

    /** Crisp 45-degree turn of the engraved outer degree bezel on tab switches. */
    void nudgeCrest() {
        bezelTargetDeg += 45f;
        if (!motionRunning) {
            bezelSmoothDeg = bezelTargetDeg;
            invalidate();
        }
    }

    /** Handles touch interactions on empty space of the PLAY landing page (plot bearing + track needle). */
    void handleChartTouch(MotionEvent e) {
        if (settingsMode || !animatedDefault || (wallpaper != null && !wallpaper.isRecycled())) return;
        if (cachedW <= 0 || cachedH <= 0) return;

        float x = e.getX();
        float y = e.getY();
        int act = e.getActionMasked();
        if (act == MotionEvent.ACTION_DOWN) {
            touchTracking = true;
            touchTargetNeedleDeg = angleFromHub(x, y);
            // Plot a temporary bearing & engraved ripple at the tapped location
            pingX = x;
            pingY = y;
            pingAge = 0f;
            hasPing = true;
            float relDeg = touchTargetNeedleDeg;
            float magBearing = hasRealCompass ? normalize360(relDeg + smoothHeadingDeg) : normalize360(relDeg);
            pingBearingDeg = Math.round(magBearing) % 360;
            OT2Feedback.tick(getContext());
            invalidate();
        } else if (act == MotionEvent.ACTION_MOVE && touchTracking) {
            touchTargetNeedleDeg = angleFromHub(x, y);
            pingX = x;
            pingY = y;
            float magBearing = hasRealCompass ? normalize360(touchTargetNeedleDeg + smoothHeadingDeg)
                    : normalize360(touchTargetNeedleDeg);
            pingBearingDeg = Math.round(magBearing) % 360;
        } else if (act == MotionEvent.ACTION_UP || act == MotionEvent.ACTION_CANCEL) {
            touchTracking = false;
        }
    }

    private float angleFromHub(float x, float y) {
        // 0 deg = straight up, clockwise positive
        double rad = Math.atan2(x - hubX, -(y - hubY));
        return (float) Math.toDegrees(rad);
    }

    private static float normalize360(float deg) {
        float r = deg % 360f;
        return r < 0f ? (r + 360f) : r;
    }

    private static float shortestDelta(float target, float current) {
        float d = (target - current) % 360f;
        if (d > 180f) d -= 360f;
        if (d < -180f) d += 360f;
        return d;
    }

    private void updateMotionState() {
        boolean want = hostResumed && isAttachedToWindow() && animatedDefault
                && (wallpaper == null || wallpaper.isRecycled());
        if (want == motionRunning) return;
        motionRunning = want;
        if (want) {
            hasBaseTilt = false;
            hasAccel = false;
            hasMag = false;
            hasHeadingInit = false;
            lastFrameNanos = 0L;
            if (sensorManager != null) {
                try {
                    if (useRotationVector && rotSensor != null) {
                        sensorManager.registerListener(this, rotSensor, SensorManager.SENSOR_DELAY_GAME);
                    } else if (accelSensor != null && magSensor != null) {
                        sensorManager.registerListener(this, accelSensor, SensorManager.SENSOR_DELAY_GAME);
                        sensorManager.registerListener(this, magSensor, SensorManager.SENSOR_DELAY_GAME);
                    }
                } catch (Exception ignored) {
                }
            }
            Choreographer.getInstance().postFrameCallback(this);
        } else {
            if (sensorManager != null) {
                try {
                    sensorManager.unregisterListener(this);
                } catch (Exception ignored) {
                }
            }
            Choreographer.getInstance().removeFrameCallback(this);
        }
    }

    @Override
    protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        updateMotionState();
    }

    @Override
    protected void onDetachedFromWindow() {
        super.onDetachedFromWindow();
        updateMotionState();
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);
        cachedW = 0;
        updateWallpaperMatrix();
    }

    private void updateWallpaperMatrix() {
        int w = getWidth(), h = getHeight();
        if (w <= 0 || h <= 0 || wallpaper == null || wallpaper.isRecycled()) return;
        float bw = wallpaper.getWidth(), bh = wallpaper.getHeight();
        if (bw <= 0 || bh <= 0) return;
        float scale = Math.max(w / bw, h / bh);
        float dx = (w - bw * scale) * 0.5f;
        float dy = (h - bh * scale) * 0.5f;
        wpMatrix.reset();
        wpMatrix.setScale(scale, scale);
        wpMatrix.postTranslate(dx, dy);
    }

    @Override
    public void doFrame(long frameTimeNanos) {
        if (!motionRunning) return;
        float dt = (lastFrameNanos == 0L) ? 0.016f : (frameTimeNanos - lastFrameNanos) * 1e-9f;
        lastFrameNanos = frameTimeNanos;
        if (dt < 0f) dt = 0f;
        if (dt > 0.05f) dt = 0.05f;
        animTime += dt;

        // Smooth tilt parallax
        float kTilt = 1f - (float) Math.exp(-7.5f * dt);
        smoothTiltX += (targetTiltX - smoothTiltX) * kTilt;
        smoothTiltY += (targetTiltY - smoothTiltY) * kTilt;

        // Liquid-damped real magnetic compass smoothing
        float kComp = 1f - (float) Math.exp(-6.2f * dt);
        smoothHeadingDeg = normalize360(smoothHeadingDeg + shortestDelta(targetHeadingDeg, smoothHeadingDeg) * kComp);

        // Outer bezel crisp turn on tab switch
        float kBez = 1f - (float) Math.exp(-9.0f * dt);
        bezelSmoothDeg += (bezelTargetDeg - bezelSmoothDeg) * kBez;

        // Inner fine needle tracks finger while held, otherwise glides smoothly back to real magnetic North!
        float desiredNeedle = touchTracking ? touchTargetNeedleDeg : (hasRealCompass ? -smoothHeadingDeg : 0f);
        float kNeedle = 1f - (float) Math.exp(-(touchTracking ? 16.0f : 7.0f) * dt);
        smoothNeedleDeg += shortestDelta(desiredNeedle, smoothNeedleDeg) * kNeedle;

        // Bearing ping ripple lifetime (~2.3s)
        if (hasPing) {
            pingAge += dt;
            if (!touchTracking && pingAge >= 2.3f) {
                hasPing = false;
            } else if (touchTracking && pingAge > 0.7f) {
                pingAge = 0.7f; // keep bearing line visible while dragging
            }
        }

        invalidate();
        Choreographer.getInstance().postFrameCallback(this);
    }

    @SuppressWarnings("deprecation")
    private int currentDisplayRotation() {
        try {
            Display disp = getDisplay();
            if (disp != null) return disp.getRotation();
            WindowManager wm = (WindowManager) getContext().getSystemService(Context.WINDOW_SERVICE);
            if (wm != null && wm.getDefaultDisplay() != null) return wm.getDefaultDisplay().getRotation();
        } catch (Exception ignored) {
        }
        return Surface.ROTATION_90;
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (!motionRunning || event == null || event.values == null) return;
        int type = event.sensor.getType();
        boolean gotMatrix = false;

        if (type == Sensor.TYPE_ROTATION_VECTOR || type == Sensor.TYPE_GAME_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(rotMatrix, event.values);
            gotMatrix = true;
        } else if (type == Sensor.TYPE_ACCELEROMETER) {
            if (!hasAccel) {
                System.arraycopy(event.values, 0, lastAccel, 0, 3);
                hasAccel = true;
            } else {
                for (int i = 0; i < 3; i++) {
                    lastAccel[i] += (event.values[i] - lastAccel[i]) * 0.22f;
                }
            }
            if (hasMag) gotMatrix = SensorManager.getRotationMatrix(rotMatrix, null, lastAccel, lastMag);
        } else if (type == Sensor.TYPE_MAGNETIC_FIELD) {
            if (!hasMag) {
                System.arraycopy(event.values, 0, lastMag, 0, 3);
                hasMag = true;
            } else {
                for (int i = 0; i < 3; i++) {
                    lastMag[i] += (event.values[i] - lastMag[i]) * 0.22f;
                }
            }
            if (hasAccel) gotMatrix = SensorManager.getRotationMatrix(rotMatrix, null, lastAccel, lastMag);
        }
        if (!gotMatrix) return;

        int rot = currentDisplayRotation();

        // 1. Real magnetic heading in landscape (gimbal-free whether flat on desk or tilted in hands!)
        // In ROTATION_90, screen-right = -Y_dev -> World (East, North) = (-R[1], -R[4]).
        // In ROTATION_270, screen-right = +Y_dev -> World (East, North) = (+R[1], +R[4]).
        if (hasRealCompass) {
            float sign = (rot == Surface.ROTATION_270) ? 1f : -1f;
            float rightEast = sign * rotMatrix[1];
            float rightNorth = sign * rotMatrix[4];
            if (rightEast * rightEast + rightNorth * rightNorth > 0.04f) {
                // Heading of screen-forward/up is 90 deg CCW from screen-right = (-rightNorth, rightEast)
                float headingRad = (float) Math.atan2(-rightNorth, rightEast);
                float deg = normalize360((float) Math.toDegrees(headingRad));
                targetHeadingDeg = deg;
                if (!hasHeadingInit) {
                    smoothHeadingDeg = deg;
                    smoothNeedleDeg = -deg;
                    hasHeadingInit = true;
                }
            }
        }

        // 2. Subtle tilt parallax derived from gravity vector in device coords (Row 2 = Up: R[6], R[7], R[8])
        float upX = rotMatrix[6];
        float upY = rotMatrix[7];
        float rawX = (rot == Surface.ROTATION_270) ? upY : -upY;
        float rawY = (rot == Surface.ROTATION_270) ? -upX : upX;
        if (!hasBaseTilt) {
            baseTiltX = rawX;
            baseTiltY = rawY;
            hasBaseTilt = true;
        } else {
            baseTiltX += (rawX - baseTiltX) * 0.015f;
            baseTiltY += (rawY - baseTiltY) * 0.015f;
        }
        float dx = (rawX - baseTiltX) * 2.4f;
        float dy = (rawY - baseTiltY) * 2.4f;
        targetTiltX = dx / (1f + Math.abs(dx));
        targetTiltY = dy / (1f + Math.abs(dy));
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    private void ensureCaches(int w, int h) {
        if (cachedW == w && cachedH == h) return;
        cachedW = w;
        cachedH = h;

        float d = OT2Theme.dp(getContext(), 1f);
        hubX = w * 0.62f;
        hubY = h * 0.47f;
        compassR = Math.min(w, h) * 0.31f;

        chartBgShader = new LinearGradient(0, 0, w, h,
                new int[] { Color.rgb(8, 9, 11), Color.rgb(14, 15, 18), Color.rgb(10, 10, 12) },
                new float[] { 0f, 0.55f, 1f }, Shader.TileMode.CLAMP);

        hubGlowShader = new RadialGradient(hubX, hubY, compassR * 2.2f,
                new int[] {
                    Color.argb(64, 218, 178, 112),
                    Color.argb(24, 158, 120, 68),
                    Color.TRANSPARENT
                },
                new float[] { 0f, 0.44f, 1f }, Shader.TileMode.CLAMP);

        railVignette = new LinearGradient(0, 0, w * 0.43f, 0,
                new int[] { Color.argb(215, 8, 8, 10), Color.argb(96, 8, 8, 10), Color.TRANSPARENT },
                new float[] { 0f, 0.54f, 1f }, Shader.TileMode.CLAMP);

        dashPaint.setStyle(Paint.Style.STROKE);
        dashPaint.setStrokeWidth(1.05f * d);
        dashPaint.setPathEffect(new DashPathEffect(new float[] { 4f * d, 5f * d }, 0f));

        // 1. Engraved nautical latitude & longitude graticule arcs
        graticulePath.reset();
        float maxR = (float) Math.hypot(w, h);
        for (int i = 1; i <= 5; i++) {
            graticulePath.addCircle(hubX, hubY, compassR * (1.28f + i * 0.55f), Path.Direction.CW);
        }
        // Gentle sweeping meridian arcs across the chart
        for (int i = 0; i < 6; i++) {
            float xOff = w * (0.20f + i * 0.16f);
            graticulePath.moveTo(xOff - w * 0.05f, -h * 0.05f);
            graticulePath.quadTo(xOff + w * 0.05f, h * 0.50f, xOff - w * 0.03f, h * 1.05f);
        }

        // 2. Fine 16-wind nautical rhumb lines fanning out from hub
        rhumbPath.reset();
        for (int i = 0; i < 16; i++) {
            double rad = Math.toRadians(i * 22.5);
            rhumbPath.moveTo(hubX + (float) Math.cos(rad) * compassR * 1.06f,
                    hubY + (float) Math.sin(rad) * compassR * 1.06f);
            rhumbPath.lineTo(hubX + (float) Math.cos(rad) * maxR,
                    hubY + (float) Math.sin(rad) * maxR);
        }

        // 3. Curved Solistia sea-trade route arcs linking the 8 destination waypoints
        seaRoutesPath.reset();
        int[][] routes = { {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 7}, {7, 5}, {5, 6}, {6, 0}, {1, 7} };
        for (int[] pair : routes) {
            float x0 = WP_X[pair[0]] * w, y0 = WP_Y[pair[0]] * h;
            float x1 = WP_X[pair[1]] * w, y1 = WP_Y[pair[1]] * h;
            float mx = (x0 + x1) * 0.5f + (y0 - y1) * 0.14f;
            float my = (y0 + y1) * 0.5f + (x1 - x0) * 0.14f;
            seaRoutesPath.moveTo(x0, y0);
            seaRoutesPath.quadTo(mx, my, x1, y1);
        }
    }

    @Override
    protected void onDraw(Canvas c) {
        int w = getWidth(), h = getHeight();
        if (w <= 0 || h <= 0) return;

        paint.reset();
        paint.setAntiAlias(true);
        strokePaint.reset();
        strokePaint.setAntiAlias(true);

        if (wallpaper != null && !wallpaper.isRecycled()) {
            drawCustomWallpaper(c, w, h);
        } else {
            drawSeaChartBackdrop(c, w, h);
        }

        // Left-rail vignette keeps navigation effortlessly crisp
        if (railVignette != null) {
            paint.setStyle(Paint.Style.FILL);
            paint.setShader(railVignette);
            c.drawRect(0, 0, w * 0.43f, h, paint);
            paint.setShader(null);
        }

        // Smooth dim scrim between Landing Page / Appearance Preview and Settings tabs
        int homeA = Color.alpha(OT2Theme.SCRIM_HOME);
        int setA = Color.alpha(OT2Theme.SCRIM_SETTINGS);
        int curA = Math.round(homeA + (setA - homeA) * scrimAlpha);
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(Color.argb(curA, 9, 9, 11));
        c.drawRect(0, 0, w, h, paint);
    }

    private void drawCustomWallpaper(Canvas c, int w, int h) {
        ensureCaches(w, h);
        c.drawColor(OT2Theme.INK_VOID);
        c.drawBitmap(wallpaper, wpMatrix, bitmapPaint);
        int dimAlpha = (wallpaperDimLevel == 0) ? 40 : (wallpaperDimLevel == 1 ? 100 : 165);
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(Color.argb(dimAlpha, 9, 9, 11));
        c.drawRect(0, 0, w, h, paint);
    }

    private void drawSeaChartBackdrop(Canvas c, int w, int h) {
        ensureCaches(w, h);
        float d = OT2Theme.dp(getContext(), 1f);
        float px = smoothTiltX * 16f * d;
        float py = smoothTiltY * 10f * d;

        // 1. Deep ink nautical backdrop + soft warm hub glow
        paint.setStyle(Paint.Style.FILL);
        paint.setShader(chartBgShader);
        c.drawRect(0, 0, w, h, paint);
        paint.setShader(hubGlowShader);
        c.save();
        c.translate(px * 0.4f, py * 0.4f);
        c.drawRect(0, 0, w, h, paint);
        c.restore();
        paint.setShader(null);

        // 2. Plane 1: Engraved nautical latitude/longitude grid & rhumb lines
        c.save();
        c.translate(px * 0.30f, py * 0.30f);
        strokePaint.setStyle(Paint.Style.STROKE);
        strokePaint.setStrokeWidth(0.75f * d);
        strokePaint.setColor(Color.argb(24, 212, 200, 174));
        c.drawPath(graticulePath, strokePaint);
        strokePaint.setColor(Color.argb(18, 212, 200, 174));
        c.drawPath(rhumbPath, strokePaint);
        c.restore();

        // 3. Plane 2: Dotted Solistia sea routes & 8 engraved waypoint pins
        c.save();
        c.translate(px * 0.58f, py * 0.58f);
        dashPaint.setColor(Color.argb(44, 212, 192, 148));
        c.drawPath(seaRoutesPath, dashPaint);
        for (int i = 0; i < WP_X.length; i++) {
            float wx = WP_X[i] * w;
            float wy = WP_Y[i] * h;
            // Waypoint glows gently when the compass needle points toward it!
            float wpAngle = angleFromHub(wx, wy);
            float diff = Math.abs(shortestDelta(wpAngle, smoothNeedleDeg));
            float glow = Math.max(0f, 1f - diff / 28f);
            if (glow > 0.05f) {
                paint.setStyle(Paint.Style.FILL);
                paint.setColor(Color.argb(Math.round(glow * 55), 236, 200, 130));
                c.drawCircle(wx, wy, 9f * d, paint);
            }
            paint.setStyle(Paint.Style.FILL);
            paint.setColor(Color.argb(Math.round(95 + glow * 135), 236, 224, 194));
            drawDiamond(c, wx, wy, (2.8f + glow * 1.3f) * d);
        }
        c.restore();

        // 4. Plane 3: Interactive Real Mariner's Compass Rose
        float cx = hubX + px * 0.82f;
        float cy = hubY + py * 0.82f;
        drawMarinersCompass(c, cx, cy, compassR, d);

        // 5. Interactive Tap-to-Plot Bearing Course & Expanding Engraved Ring
        if (hasPing) {
            float t = Math.min(1f, pingAge / 2.3f);
            float fade = touchTracking ? 0.90f : (1f - t) * (1f - t);
            float ringR = (10f + Math.min(pingAge, 0.85f) * 52f) * d;

            // Dotted bearing course from compass hub to tapped point
            dashPaint.setColor(Color.argb(Math.round(fade * 145), 236, 214, 162));
            c.drawLine(cx, cy, pingX, pingY, dashPaint);

            // Expanding engraved compass ring at tapped point
            strokePaint.setStyle(Paint.Style.STROKE);
            strokePaint.setStrokeWidth(1.2f * d);
            strokePaint.setColor(Color.argb(Math.round(fade * 165), 236, 224, 192));
            c.drawCircle(pingX, pingY, ringR, strokePaint);
            strokePaint.setStrokeWidth(0.75f * d);
            strokePaint.setColor(Color.argb(Math.round(fade * 95), 212, 186, 132));
            c.drawCircle(pingX, pingY, ringR * 0.55f, strokePaint);

            paint.setStyle(Paint.Style.FILL);
            paint.setColor(Color.argb(Math.round(fade * 220), 236, 230, 214));
            drawDiamond(c, pingX, pingY, 3.2f * d);

            // Bearing degree tag beside waypoint
            textPaint.setTypeface(OT2Theme.monoBold());
            textPaint.setTextSize(10f * d);
            textPaint.setTextAlign(Paint.Align.LEFT);
            textPaint.setColor(Color.argb(Math.round(fade * 210), 236, 226, 200));
            c.drawText(String.format(java.util.Locale.US, "%03d° %s",
                    pingBearingDeg, compassPointLabel(pingBearingDeg)), pingX + 10 * d, pingY - 8 * d, textPaint);
        }

        // 6. Sparse quiet dust motes
        paint.setStyle(Paint.Style.FILL);
        for (int i = 0; i < MOTE_COUNT; i++) {
            float my = (moteY[i] - animTime * moteSpeed[i]) % 1f;
            if (my < 0f) my += 1f;
            float sway = (float) Math.sin(animTime * 0.6f + motePhase[i]) * 14f * d;
            float mx = moteX[i] * w + sway + px * 1.15f;
            float pyPos = my * h + py * 0.85f;
            float env = (float) Math.sin(my * Math.PI);
            paint.setColor(Color.argb(Math.round(env * 125), 240, 226, 194));
            c.drawCircle(mx, pyPos, 1.3f * d, paint);
        }
    }

    private void drawMarinersCompass(Canvas c, float cx, float cy, float r, float d) {
        // Outer degree bezel (rotates crisply by 45 deg on tab switches)
        c.save();
        c.translate(cx, cy);
        c.rotate(bezelSmoothDeg);
        strokePaint.setStyle(Paint.Style.STROKE);
        strokePaint.setStrokeWidth(1.2f * d);
        strokePaint.setColor(Color.argb(95, 212, 200, 174));
        c.drawCircle(0, 0, r * 1.06f, strokePaint);
        strokePaint.setStrokeWidth(0.8f * d);
        strokePaint.setColor(Color.argb(58, 212, 200, 174));
        c.drawCircle(0, 0, r * 0.96f, strokePaint);

        for (int i = 0; i < 72; i++) {
            double a = Math.toRadians(i * 5.0);
            float inner = (i % 9 == 0) ? r * 0.90f : ((i % 3 == 0) ? r * 0.94f : r * 0.97f);
            strokePaint.setStrokeWidth((i % 9 == 0 ? 1.2f : 0.7f) * d);
            strokePaint.setColor(Color.argb(i % 9 == 0 ? 115 : 52, 224, 214, 190));
            c.drawLine((float) Math.cos(a) * inner, (float) Math.sin(a) * inner,
                    (float) Math.cos(a) * r * 1.04f, (float) Math.sin(a) * r * 1.04f, strokePaint);
        }
        c.restore();

        // Main 8-Pointed Mariner's Compass Card (rotates LIVE with real magnetic North!)
        float roseAngle = hasRealCompass ? -smoothHeadingDeg : 0f;
        c.save();
        c.translate(cx, cy);
        c.rotate(roseAngle);

        // Diagonal 4 points (NE / SE / SW / NW)
        drawCompassQuads(c, r * 0.64f, r * 0.10f, 45f,
                Color.argb(115, 196, 176, 138), Color.argb(125, 58, 52, 44));
        // Cardinal 4 points (N / E / S / W) - North tip highlighted in warm ember-crimson!
        drawCompassQuadsWithNorth(c, r * 0.88f, r * 0.135f,
                Color.argb(180, 236, 228, 208), Color.argb(170, 74, 68, 60),
                Color.argb(225, 186, 62, 52), Color.argb(215, 122, 34, 28));

        // Engraved N / E / S / W cardinal letters riding the real compass ring
        textPaint.setTypeface(OT2Theme.serifBold());
        textPaint.setTextSize(12.5f * d);
        textPaint.setTextAlign(Paint.Align.CENTER);
        Paint.FontMetrics fm = textPaint.getFontMetrics();
        float baseOff = -(fm.ascent + fm.descent) * 0.5f;
        for (int i = 0; i < 4; i++) {
            double a = Math.toRadians(i * 90.0 - 90.0);
            float lx = (float) Math.cos(a) * r * 1.18f;
            float ly = (float) Math.sin(a) * r * 1.18f;
            c.save();
            c.translate(lx, ly);
            c.rotate(-roseAngle); // keep N/E/S/W letters upright and readable!
            textPaint.setColor(i == 0 ? Color.argb(235, 226, 118, 92) : Color.argb(150, 224, 214, 192));
            c.drawText(CARDINALS[i], 0, baseOff, textPaint);
            c.restore();
        }
        c.restore();

        // Fine Interactive Inner Needle (tracks finger when held, otherwise locks onto real magnetic North!)
        c.save();
        c.translate(cx, cy);
        c.rotate(smoothNeedleDeg);
        needlePath.reset();
        needlePath.moveTo(0, -r * 0.92f);
        needlePath.lineTo(3.2f * d, 0);
        needlePath.lineTo(0, r * 0.34f);
        needlePath.lineTo(-3.2f * d, 0);
        needlePath.close();
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(touchTracking ? Color.argb(235, 245, 214, 146) : Color.argb(210, 236, 230, 214));
        c.drawPath(needlePath, paint);

        // Center brass pivot cap
        paint.setColor(OT2Theme.INK_VOID);
        c.drawCircle(0, 0, 7.5f * d, paint);
        strokePaint.setStyle(Paint.Style.STROKE);
        strokePaint.setStrokeWidth(1.4f * d);
        strokePaint.setColor(OT2Theme.IVORY);
        c.drawCircle(0, 0, 7.5f * d, strokePaint);
        paint.setColor(OT2Theme.EMBER);
        c.drawCircle(0, 0, 2.8f * d, paint);
        c.restore();

        // Subtle live magnetic heading readout below the compass (e.g. "018° NNE")
        if (hasRealCompass && !settingsMode) {
            int deg = Math.round(smoothHeadingDeg) % 360;
            textPaint.setTypeface(OT2Theme.monoBold());
            textPaint.setTextSize(10.2f * d);
            textPaint.setTextAlign(Paint.Align.CENTER);
            textPaint.setColor(Color.argb(138, 212, 200, 174));
            c.drawText(String.format(java.util.Locale.US, "%03d°  %s", deg, compassPointLabel(deg)),
                    cx, cy + r * 1.38f, textPaint);
        }
    }

    private void drawCompassQuads(Canvas c, float len, float halfW, float startDeg, int lit, int dark) {
        paint.setStyle(Paint.Style.FILL);
        for (int i = 0; i < 4; i++) {
            double a = Math.toRadians(startDeg + i * 90.0 - 90.0);
            drawNeedleHalfPair(c, a, len, halfW, lit, dark);
        }
    }

    private void drawCompassQuadsWithNorth(Canvas c, float len, float halfW,
                                           int lit, int dark, int northLit, int northDark) {
        paint.setStyle(Paint.Style.FILL);
        for (int i = 0; i < 4; i++) {
            double a = Math.toRadians(i * 90.0 - 90.0);
            drawNeedleHalfPair(c, a, len, halfW, i == 0 ? northLit : lit, i == 0 ? northDark : dark);
        }
    }

    private void drawNeedleHalfPair(Canvas c, double a, float len, float halfW, int lit, int dark) {
        double lA = a - Math.PI * 0.5;
        double rA = a + Math.PI * 0.5;
        float tx = (float) Math.cos(a) * len;
        float ty = (float) Math.sin(a) * len;

        starLitPath.reset();
        starLitPath.moveTo(0, 0);
        starLitPath.lineTo(tx, ty);
        starLitPath.lineTo((float) Math.cos(lA) * halfW, (float) Math.sin(lA) * halfW);
        starLitPath.close();
        paint.setColor(lit);
        c.drawPath(starLitPath, paint);

        starDarkPath.reset();
        starDarkPath.moveTo(0, 0);
        starDarkPath.lineTo(tx, ty);
        starDarkPath.lineTo((float) Math.cos(rA) * halfW, (float) Math.sin(rA) * halfW);
        starDarkPath.close();
        paint.setColor(dark);
        c.drawPath(starDarkPath, paint);
    }

    private void drawDiamond(Canvas c, float cx, float cy, float r) {
        tmpDiamond.reset();
        tmpDiamond.moveTo(cx, cy - r);
        tmpDiamond.lineTo(cx + r, cy);
        tmpDiamond.lineTo(cx, cy + r);
        tmpDiamond.lineTo(cx - r, cy);
        tmpDiamond.close();
        c.drawPath(tmpDiamond, paint);
    }

    private static String compassPointLabel(int deg) {
        int idx = Math.round(((deg % 360) + 360) % 360 / 45f) % 8;
        return COMPASS_PTS[idx];
    }
}
