package io.github.octopath2recomp;

import android.content.Context;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioTrack;
import android.os.Build;
import android.os.VibrationAttributes;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.os.VibratorManager;

/**
 * Tactile haptics (API 29+, HyperOS/MIUI USAGE_MEDIA-safe) and synthesized acoustic chime /
 * wooden-pluck UI sound effects inspired by Octopath Traveler II menus (zero external assets,
 * instant AudioTrack MODE_STATIC playback).
 */
final class OT2Feedback {
    private static final int SAMPLE_RATE = 22050;
    private static final int SFX_TICK = 0;
    private static final int SFX_TAB = 1;
    private static final int SFX_CONFIRM = 2;
    private static final int SFX_CANCEL = 3;
    private static final int SFX_COUNT = 4;

    private static boolean initialized = false;
    private static boolean sfxEnabled = true;
    private static boolean hapticsEnabled = true;
    private static final AudioTrack[] tracks = new AudioTrack[SFX_COUNT];
    private static Vibrator cachedVibrator;

    static synchronized void init(Context context) {
        if (context == null) return;
        Context app = context.getApplicationContext();
        if (cachedVibrator == null) {
            cachedVibrator = resolveVibrator(app);
        }
        if (initialized) return;
        initialized = true;
        try {
            tracks[SFX_TICK] = buildStaticTrack(synthTick());
            tracks[SFX_TAB] = buildStaticTrack(synthTab());
            tracks[SFX_CONFIRM] = buildStaticTrack(synthConfirm());
            tracks[SFX_CANCEL] = buildStaticTrack(synthCancel());
        } catch (Throwable ignored) {
        }
    }

    static void setSfxEnabled(boolean enabled) { sfxEnabled = enabled; }
    static boolean isSfxEnabled() { return sfxEnabled; }
    static void setHapticsEnabled(boolean enabled) { hapticsEnabled = enabled; }
    static boolean isHapticsEnabled() { return hapticsEnabled; }

    static void release() {
        for (int i = 0; i < SFX_COUNT; i++) {
            if (tracks[i] != null) {
                try { tracks[i].release(); } catch (Throwable ignored) {}
                tracks[i] = null;
            }
        }
        initialized = false;
    }

    static void tick(Context ctx) {
        init(ctx);
        vibrate(18, 165);
        playSfx(SFX_TICK);
    }

    static void click(Context ctx) {
        init(ctx);
        vibrate(24, 200);
        playSfx(SFX_TICK);
    }

    static void tab(Context ctx) {
        init(ctx);
        vibrate(24, 190);
        playSfx(SFX_TAB);
    }

    static void confirm(Context ctx) {
        init(ctx);
        vibrate(38, 240);
        playSfx(SFX_CONFIRM);
    }

    static void cancel(Context ctx) {
        init(ctx);
        vibrate(20, 165);
        playSfx(SFX_CANCEL);
    }

    private static Vibrator resolveVibrator(Context ctx) {
        try {
            if (Build.VERSION.SDK_INT >= 31) {
                VibratorManager vm = (VibratorManager) ctx.getSystemService(Context.VIBRATOR_MANAGER_SERVICE);
                if (vm != null) return vm.getDefaultVibrator();
            }
            @SuppressWarnings("deprecation")
            Vibrator v = (Vibrator) ctx.getSystemService(Context.VIBRATOR_SERVICE);
            return v;
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static void vibrate(long ms, int amplitude) {
        if (!hapticsEnabled) return;
        Vibrator v = cachedVibrator;
        if (v == null) return;
        try {
            if (!v.hasVibrator()) return;
            int amp = v.hasAmplitudeControl() ? amplitude : VibrationEffect.DEFAULT_AMPLITUDE;
            VibrationEffect eff = VibrationEffect.createOneShot(ms, amp);
            if (Build.VERSION.SDK_INT >= 33) {
                VibrationAttributes attrs = VibrationAttributes.createForUsage(VibrationAttributes.USAGE_MEDIA);
                v.vibrate(eff, attrs);
            } else {
                @SuppressWarnings("deprecation")
                AudioAttributes aa = new AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_GAME)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                        .build();
                v.vibrate(eff, aa);
            }
        } catch (Throwable ignored) {
        }
    }

    private static synchronized void playSfx(int id) {
        if (!sfxEnabled || id < 0 || id >= SFX_COUNT) return;
        AudioTrack t = tracks[id];
        if (t == null || t.getState() != AudioTrack.STATE_INITIALIZED) return;
        try {
            if (t.getPlayState() == AudioTrack.PLAYSTATE_PLAYING) {
                t.stop();
            }
            t.reloadStaticData();
            t.play();
        } catch (Throwable ignored) {
        }
    }

    private static AudioTrack buildStaticTrack(short[] pcm) {
        int byteLen = pcm.length * 2;
        AudioAttributes attrs = new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build();
        AudioFormat fmt = new AudioFormat.Builder()
                .setSampleRate(SAMPLE_RATE)
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build();
        AudioTrack track = new AudioTrack(attrs, fmt, byteLen, AudioTrack.MODE_STATIC,
                AudioManager.AUDIO_SESSION_ID_GENERATE);
        // NOTE: MODE_STATIC starts in STATE_NO_STATIC_DATA and transitions to STATE_INITIALIZED AFTER write().
        track.write(pcm, 0, pcm.length);
        return track;
    }

    /** Crisp warm wooden/harp pluck tick for toggles & buttons (~42 ms). */
    private static short[] synthTick() {
        int n = (int) (SAMPLE_RATE * 0.042f);
        short[] out = new short[n];
        long seed = 0x41B92C5FL;
        double phase = 0.0;
        for (int i = 0; i < n; i++) {
            float t = i / (float) SAMPLE_RATE;
            float env = (float) Math.exp(-t * 88f) * Math.min(1f, i / 20f);
            float freq = 1040f - 280f * Math.min(1f, t / 0.025f);
            phase += 2.0 * Math.PI * freq / SAMPLE_RATE;
            seed = seed * 6364136223846793005L + 1442695040888963407L;
            float tapNoise = ((seed >> 33) / (float) Integer.MAX_VALUE) * (float) Math.exp(-t * 240f);
            double sig = 0.64 * Math.sin(phase) + 0.24 * Math.sin(phase * 2.0) + 0.22 * tapNoise;
            out[i] = clamp16(sig * env * 0.42);
        }
        return out;
    }

    /** Soft parchment-turn & warm acoustic fifth chime for tab switches (~82 ms). */
    private static short[] synthTab() {
        int n = (int) (SAMPLE_RATE * 0.082f);
        short[] out = new short[n];
        long seed = 0x6D3A1F85L;
        float prevNoise = 0f;
        for (int i = 0; i < n; i++) {
            float t = i / (float) SAMPLE_RATE;
            float attack = Math.min(1f, i / 28f);
            float toneEnv = (float) Math.exp(-t * 42f);
            float airEnv = (float) Math.exp(-t * 78f);
            seed = seed * 6364136223846793005L + 1442695040888963407L;
            float rawNoise = (seed >> 33) / (float) Integer.MAX_VALUE;
            float hpNoise = (rawNoise - prevNoise) * 0.50f;
            prevNoise = rawNoise;
            double tone = 0.56 * Math.sin(2.0 * Math.PI * 587.33 * t)
                    + 0.34 * Math.sin(2.0 * Math.PI * 880.0 * t)
                    + 0.16 * Math.sin(2.0 * Math.PI * 1760.0 * t);
            double sig = (tone * toneEnv + 0.28 * hpNoise * airEnv) * attack;
            out[i] = clamp16(sig * 0.42);
        }
        return out;
    }

    /** Warm rising harp-chord arpeggio for PLAY launch (~190 ms). */
    private static short[] synthConfirm() {
        int n = (int) (SAMPLE_RATE * 0.190f);
        short[] out = new short[n];
        double[] freqs = { 523.25, 659.25, 783.99, 1046.50 }; // C5 - E5 - G5 - C6
        float[] starts = { 0f, 0.022f, 0.044f, 0.066f };
        for (int i = 0; i < n; i++) {
            float t = i / (float) SAMPLE_RATE;
            double sum = 0.0;
            for (int k = 0; k < freqs.length; k++) {
                float dt = t - starts[k];
                if (dt < 0f) continue;
                float env = (float) Math.exp(-dt * 19f) * Math.min(1f, dt / 0.004f);
                sum += env * (0.70 * Math.sin(2.0 * Math.PI * freqs[k] * dt)
                        + 0.30 * Math.sin(2.0 * Math.PI * freqs[k] * 2.0 * dt));
            }
            out[i] = clamp16(sum * 0.30);
        }
        return out;
    }

    /** Gentle descending wooden interval for Back/Cancel (~56 ms). */
    private static short[] synthCancel() {
        int n = (int) (SAMPLE_RATE * 0.056f);
        short[] out = new short[n];
        double phase = 0.0;
        for (int i = 0; i < n; i++) {
            float t = i / (float) SAMPLE_RATE;
            float env = (float) Math.exp(-t * 58f) * Math.min(1f, i / 22f);
            double f = 540.0 - 180.0 * Math.min(1.0, t / 0.048);
            phase += 2.0 * Math.PI * f / SAMPLE_RATE;
            out[i] = clamp16(Math.sin(phase) * env * 0.36);
        }
        return out;
    }

    private static short clamp16(double v) {
        int s = (int) Math.round(v * 32767.0);
        if (s > 32767) return 32767;
        if (s < -32768) return -32768;
        return (short) s;
    }
}
