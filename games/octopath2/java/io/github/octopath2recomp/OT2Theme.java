package io.github.octopath2recomp;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Shader;
import android.graphics.Typeface;

/**
 * Authentic Octopath Traveler II visual design tokens:
 * pure smoky charcoal-black surfaces (zero navy blue, zero chamfered sci-fi octagons),
 * razor-thin muted bronze-silver hairlines, warm ivory selection highlights, and
 * understated ember-terracotta accents inspired by OT2's real pause & battle menus.
 */
final class OT2Theme {
    // True neutral smoky charcoal-black palette (authentic OT2 menu ink)
    static final int INK_VOID        = Color.rgb(9, 9, 11);           // #09090B
    static final int SHEET_BG        = Color.argb(204, 13, 13, 16);   // #CC0D0D10 unified settings sheet
    static final int SHEET_ELEVATED  = Color.argb(232, 20, 20, 24);
    static final int MODAL_BG        = Color.argb(246, 15, 15, 18);
    static final int CHANNEL_BG      = Color.argb(185, 8, 8, 10);

    // Muted antique bronze-silver rules (restrained, never neon yellow)
    static final int RULE_SUBTLE     = Color.argb(58, 182, 172, 150); // hairline row divider
    static final int RULE_MID        = Color.argb(122, 182, 172, 150);
    static final int RULE_STRONG     = Color.argb(200, 212, 200, 174);

    // Warm ivory & ember accents (OT2 cursor highlight / Boost amber / Break crimson)
    static final int IVORY           = Color.rgb(236, 230, 214);      // #ECE6D6 primary active fill & text
    static final int IVORY_SOFT      = Color.rgb(212, 204, 186);
    static final int TEXT_MUTED      = Color.rgb(154, 150, 142);      // warm stone-gray secondary text
    static final int TEXT_DARK       = Color.rgb(16, 16, 19);         // crisp dark ink on ivory

    static final int EMBER           = Color.rgb(196, 126, 58);       // #C47E3A warm lantern amber
    static final int EMBER_WARN      = Color.rgb(226, 164, 72);       // setup warning highlight
    static final int OVERRIDE_FILL   = Color.rgb(144, 52, 42);        // #90342A muted terracotta override
    static final int AUTO_FILL       = Color.rgb(44, 42, 38);         // calm charcoal-bronze for Auto
    static final int OK_SAGE         = Color.rgb(138, 194, 146);

    // Scrims for Landing Page (open art) vs Settings (calm reading)
    static final int SCRIM_HOME      = Color.argb(54, 9, 9, 11);
    static final int SCRIM_SETTINGS  = Color.argb(176, 9, 9, 11);

    private static Typeface sSerifBold;
    private static Typeface sSerifRegular;
    private static Typeface sLabelMedium;
    private static Typeface sBodyRegular;
    private static Typeface sMonoBold;

    static Typeface serifBold() {
        if (sSerifBold == null) sSerifBold = Typeface.create(Typeface.SERIF, Typeface.BOLD);
        return sSerifBold;
    }

    static Typeface serifRegular() {
        if (sSerifRegular == null) sSerifRegular = Typeface.create(Typeface.SERIF, Typeface.NORMAL);
        return sSerifRegular;
    }

    static Typeface labelMedium() {
        if (sLabelMedium == null) sLabelMedium = Typeface.create("sans-serif-medium", Typeface.NORMAL);
        return sLabelMedium;
    }

    static Typeface bodyRegular() {
        if (sBodyRegular == null) sBodyRegular = Typeface.create("sans-serif", Typeface.NORMAL);
        return sBodyRegular;
    }

    static Typeface monoBold() {
        if (sMonoBold == null) sMonoBold = Typeface.create("monospace", Typeface.BOLD);
        return sMonoBold;
    }

    static float dp(Context c, float v) {
        return v * c.getResources().getDisplayMetrics().density;
    }

    static int dpx(Context c, float v) {
        return Math.round(dp(c, v));
    }

    /** Crisp OT2 right-pointing selection arrow / cursor chevron. */
    static void drawCursorArrow(Canvas c, Paint p, Path tmp, float x, float cy, float size) {
        tmp.reset();
        tmp.moveTo(x, cy - size * 0.65f);
        tmp.lineTo(x + size, cy);
        tmp.lineTo(x, cy + size * 0.65f);
        tmp.lineTo(x + size * 0.28f, cy);
        tmp.close();
        p.setStyle(Paint.Style.FILL);
        c.drawPath(tmp, p);
    }

    /** Draws OT2's signature luminous horizontal highlight wash (warm ivory fading left-to-right). */
    static void drawLuminousBar(Canvas c, Paint p, float l, float t, float r, float b,
                                int startAlpha, int midAlpha, boolean warn) {
        int cr = warn ? 226 : 236;
        int cg = warn ? 164 : 228;
        int cb = warn ? 72 : 208;
        p.setStyle(Paint.Style.FILL);
        p.setShader(new LinearGradient(l, 0, r, 0,
                new int[] {
                    Color.argb(startAlpha, cr, cg, cb),
                    Color.argb(midAlpha, cr, cg, cb),
                    Color.argb(0, cr, cg, cb)
                },
                new float[] { 0f, 0.58f, 1f }, Shader.TileMode.CLAMP));
        c.drawRect(l, t, r, b, p);
        p.setShader(null);
    }

    /** Draws a sharp-cornered OT2 dark panel with crisp thin top/bottom/outer hairlines (0dp corners). */
    static void drawSharpPanel(Canvas c, Paint fillPaint, Paint strokePaint,
                               float l, float t, float r, float b,
                               int fillColor, int borderColor, float strokeW) {
        fillPaint.setStyle(Paint.Style.FILL);
        fillPaint.setColor(fillColor);
        c.drawRect(l, t, r, b, fillPaint);

        if (borderColor != 0 && strokeW > 0f) {
            strokePaint.setStyle(Paint.Style.STROKE);
            strokePaint.setStrokeWidth(strokeW);
            strokePaint.setColor(borderColor);
            c.drawRect(l, t, r, b, strokePaint);
        }
    }
}
