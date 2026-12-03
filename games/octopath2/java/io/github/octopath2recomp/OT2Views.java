package io.github.octopath2recomp;

import android.animation.Animator;
import android.animation.AnimatorListenerAdapter;
import android.animation.ObjectAnimator;
import android.animation.ValueAnimator;
import android.app.Dialog;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Shader;
import android.graphics.drawable.ColorDrawable;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.view.animation.DecelerateInterpolator;
import android.view.animation.LinearInterpolator;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.List;

/**
 * Authentic Octopath Traveler II sharp-cornered UI primitives:
 * smoky charcoal surfaces, razor-thin bronze-silver rules, luminous horizontal selection washes,
 * pointed cursor arrows, Compass & Stage Curtain cold-start intro, and full controller dialogs.
 */
final class OT2Views {

    private static boolean sXboxGamepadLayout = false;
    private static boolean sControllerMode = false;

    static void setXboxGamepadLayout(boolean xbox) { sXboxGamepadLayout = xbox; }
    static boolean isXboxGamepadLayout() { return sXboxGamepadLayout; }
    static void setControllerModeActive(boolean active) { sControllerMode = active; }
    static boolean isControllerModeActive() { return sControllerMode; }

    static boolean isConfirmKey(int keyCode) {
        if (keyCode == KeyEvent.KEYCODE_DPAD_CENTER || keyCode == KeyEvent.KEYCODE_ENTER
                || keyCode == KeyEvent.KEYCODE_NUMPAD_ENTER) return true;
        return sXboxGamepadLayout ? (keyCode == KeyEvent.KEYCODE_BUTTON_A) : (keyCode == KeyEvent.KEYCODE_BUTTON_B);
    }

    static boolean isBackKey(int keyCode) {
        if (keyCode == KeyEvent.KEYCODE_BACK || keyCode == KeyEvent.KEYCODE_ESCAPE) return true;
        return sXboxGamepadLayout ? (keyCode == KeyEvent.KEYCODE_BUTTON_B) : (keyCode == KeyEvent.KEYCODE_BUTTON_A);
    }

    // ---- 1. Clean Classic Serif Masthead (no redundant version below title) ----

    static final class MastheadView extends View {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        MastheadView(Context context) {
            super(context);
        }

        @Override
        protected void onMeasure(int wSpec, int hSpec) {
            setMeasuredDimension(MeasureSpec.getSize(wSpec), OT2Theme.dpx(getContext(), 50));
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth();
            float left = 10 * d;

            textPaint.setTypeface(OT2Theme.serifBold());
            textPaint.setTextAlign(Paint.Align.LEFT);
            textPaint.setLetterSpacing(0.14f);
            textPaint.setTextSize(15f * d);
            textPaint.setColor(OT2Theme.IVORY);
            c.drawText("OCTOPATH", left, 19 * d, textPaint);

            textPaint.setTypeface(OT2Theme.serifRegular());
            textPaint.setLetterSpacing(0.22f);
            textPaint.setTextSize(11.5f * d);
            textPaint.setColor(OT2Theme.IVORY_SOFT);
            c.drawText("TRAVELER II", left, 35 * d, textPaint);

            // Subtle fading horizontal hairline underneath
            paint.setStyle(Paint.Style.FILL);
            paint.setShader(new LinearGradient(left, 0, w - 12 * d, 0,
                    OT2Theme.RULE_MID, Color.TRANSPARENT, Shader.TileMode.CLAMP));
            c.drawRect(left, 44 * d, w - 12 * d, 45 * d, paint);
            paint.setShader(null);
        }
    }

    // ---- 2. Authentic OT2 Left-Rail Navigation Item ----

    static final class NavTabView extends View {
        private final String label;
        private boolean active = false;
        private boolean railFocused = false;
        private boolean pressed = false;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path tmpPath = new Path();

        NavTabView(Context context, String label) {
            super(context);
            this.label = label;
            setClickable(true);
            setFocusable(false);
        }

        void setActive(boolean a, boolean animate) {
            if (this.active == a && animate) return;
            this.active = a;
            float targetX = a ? OT2Theme.dp(getContext(), 5f) : 0f;
            if (animate) {
                ObjectAnimator anim = ObjectAnimator.ofFloat(this, "translationX", targetX);
                anim.setDuration(140);
                anim.setInterpolator(new DecelerateInterpolator());
                anim.start();
            } else {
                setTranslationX(targetX);
            }
            invalidate();
        }

        void setRailFocused(boolean focused) {
            if (this.railFocused != focused) {
                this.railFocused = focused;
                invalidate();
            }
        }

        @Override
        public boolean onTouchEvent(MotionEvent e) {
            if (e.getAction() == MotionEvent.ACTION_DOWN) {
                pressed = true;
                invalidate();
            } else if (e.getAction() == MotionEvent.ACTION_UP || e.getAction() == MotionEvent.ACTION_CANCEL) {
                pressed = false;
                invalidate();
            }
            return super.onTouchEvent(e);
        }

        @Override
        protected void onMeasure(int wSpec, int hSpec) {
            setMeasuredDimension(MeasureSpec.getSize(wSpec), OT2Theme.dpx(getContext(), 40));
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();
            float right = w - 10 * d;

            if (railFocused || active || pressed) {
                int startA = railFocused ? 74 : (pressed ? 62 : 42);
                int midA = railFocused ? 34 : 18;
                OT2Theme.drawLuminousBar(c, paint, 4 * d, 2 * d, right, h - 2 * d, startA, midA, false);

                // Razor-thin top & bottom fading hairlines (classic OT2 selected bar)
                paint.setStyle(Paint.Style.FILL);
                int ruleCol = railFocused ? OT2Theme.IVORY : OT2Theme.RULE_MID;
                paint.setShader(new LinearGradient(4 * d, 0, right, 0, ruleCol, Color.TRANSPARENT, Shader.TileMode.CLAMP));
                c.drawRect(4 * d, 2 * d, right, 3 * d, paint);
                c.drawRect(4 * d, h - 3 * d, right, h - 2 * d, paint);
                paint.setShader(null);

                // Crisp left accent tick & pointed OT2 cursor
                paint.setColor(railFocused ? OT2Theme.IVORY : OT2Theme.EMBER);
                c.drawRect(4 * d, 2 * d, 6.5f * d, h - 2 * d, paint);

                paint.setColor(OT2Theme.IVORY);
                OT2Theme.drawCursorArrow(c, paint, tmpPath, 12 * d, h * 0.5f, (railFocused ? 6.5f : 5.2f) * d);
            }

            textPaint.setTypeface(active || railFocused ? OT2Theme.serifBold() : OT2Theme.serifRegular());
            textPaint.setTextSize((active || railFocused ? 14.5f : 13.5f) * d);
            textPaint.setLetterSpacing(0.08f);
            textPaint.setTextAlign(Paint.Align.LEFT);
            textPaint.setColor(active || railFocused ? OT2Theme.IVORY : OT2Theme.TEXT_MUTED);
            Paint.FontMetrics fm = textPaint.getFontMetrics();
            float base = h * 0.5f - (fm.ascent + fm.descent) * 0.5f;
            c.drawText(label, 24 * d, base, textPaint);
        }
    }

    // ---- 3. Crisp Sharp-Cornered OT2 Action Button ----

    static final class ActionButton extends View {
        private String text;
        private final boolean primary;
        private boolean accentStyle = false;
        private boolean warningStyle = false;
        private boolean pressed = false;
        private boolean controllerFocused = false;
        private boolean heroSheenEnabled = false;
        private float sheenPhase = 0f;
        private ValueAnimator sheenAnim;
        private final int fixedHeightDp;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        ActionButton(Context context, String text, boolean primary, int heightDp) {
            super(context);
            this.text = text;
            this.primary = primary;
            this.fixedHeightDp = heightDp;
            setClickable(true);
            setFocusable(false);
        }

        void setText(String t) {
            this.text = t;
            requestLayout();
            invalidate();
        }

        void setWarningStyle(boolean warn) {
            if (this.warningStyle != warn) {
                this.warningStyle = warn;
                invalidate();
            }
        }

        void setAccentStyle(boolean accent) {
            if (this.accentStyle != accent) {
                this.accentStyle = accent;
                invalidate();
            }
        }

        void setControllerFocused(boolean focused) {
            if (this.controllerFocused != focused) {
                this.controllerFocused = focused;
                invalidate();
            }
        }

        void enableHeroSheen(boolean enable) {
            if (this.heroSheenEnabled == enable) return;
            this.heroSheenEnabled = enable;
            updateSheenAnim();
        }

        private void updateSheenAnim() {
            if (heroSheenEnabled && isAttachedToWindow()) {
                if (sheenAnim == null) {
                    sheenAnim = ValueAnimator.ofFloat(-0.35f, 1.50f);
                    sheenAnim.setDuration(3200);
                    sheenAnim.setRepeatCount(ValueAnimator.INFINITE);
                    sheenAnim.setInterpolator(new LinearInterpolator());
                    sheenAnim.addUpdateListener(new ValueAnimator.AnimatorUpdateListener() {
                        @Override
                        public void onAnimationUpdate(ValueAnimator a) {
                            sheenPhase = (Float) a.getAnimatedValue();
                            invalidate();
                        }
                    });
                    sheenAnim.start();
                }
            } else if (sheenAnim != null) {
                sheenAnim.cancel();
                sheenAnim = null;
            }
        }

        @Override
        protected void onAttachedToWindow() {
            super.onAttachedToWindow();
            updateSheenAnim();
        }

        @Override
        protected void onDetachedFromWindow() {
            super.onDetachedFromWindow();
            if (sheenAnim != null) {
                sheenAnim.cancel();
                sheenAnim = null;
            }
        }

        @Override
        public boolean onTouchEvent(MotionEvent e) {
            if (!isEnabled()) return false;
            if (e.getAction() == MotionEvent.ACTION_DOWN) {
                pressed = true;
                invalidate();
            } else if (e.getAction() == MotionEvent.ACTION_UP || e.getAction() == MotionEvent.ACTION_CANCEL) {
                pressed = false;
                invalidate();
            }
            return super.onTouchEvent(e);
        }

        @Override
        public boolean performClick() {
            if (!isEnabled()) return false;
            if (!primary) OT2Feedback.click(getContext());
            return super.performClick();
        }

        @Override
        protected void onMeasure(int wSpec, int hSpec) {
            float d = OT2Theme.dp(getContext(), 1f);
            int h = OT2Theme.dpx(getContext(), fixedHeightDp);
            int wMode = MeasureSpec.getMode(wSpec);
            int wSize = MeasureSpec.getSize(wSpec);
            if (wMode == MeasureSpec.EXACTLY) {
                setMeasuredDimension(wSize, h);
                return;
            }
            textPaint.setTypeface(primary ? OT2Theme.serifBold() : OT2Theme.labelMedium());
            textPaint.setTextSize((primary ? 16.5f : 12f) * d);
            float tw = textPaint.measureText(text != null ? text : "");
            int desired = Math.round(tw + (primary ? 44 : 26) * d);
            int minW = OT2Theme.dpx(getContext(), primary ? 132 : 76);
            int w = Math.max(minW, desired);
            if (wMode == MeasureSpec.AT_MOST) w = Math.min(w, wSize);
            setMeasuredDimension(w, h);
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();

            if (primary) {
                int fill = warningStyle
                        ? (pressed ? Color.rgb(186, 134, 52) : OT2Theme.EMBER_WARN)
                        : (pressed ? Color.rgb(206, 198, 180) : OT2Theme.IVORY);
                int border = controllerFocused ? Color.WHITE : OT2Theme.RULE_STRONG;
                OT2Theme.drawSharpPanel(c, paint, strokePaint,
                        1 * d, 1 * d, w - 1 * d, h - 1 * d, fill, border, (controllerFocused ? 2.0f : 1.0f) * d);

                // Subtle warm sheen sweep on hero PLAY plaque
                if (heroSheenEnabled && sheenPhase >= -0.25f && sheenPhase <= 1.25f) {
                    float sx = sheenPhase * w;
                    float sw = 38f * d;
                    paint.setStyle(Paint.Style.FILL);
                    paint.setShader(new LinearGradient(sx - sw, 0, sx + sw, 0,
                            new int[] { Color.TRANSPARENT, Color.argb(64, 255, 255, 255), Color.TRANSPARENT },
                            new float[] { 0f, 0.5f, 1f }, Shader.TileMode.CLAMP));
                    c.drawRect(2 * d, 2 * d, w - 2 * d, h - 2 * d, paint);
                    paint.setShader(null);
                }

                // Quiet inner hairline frame (editorial bookplate look)
                strokePaint.setStyle(Paint.Style.STROKE);
                strokePaint.setStrokeWidth(0.9f * d);
                strokePaint.setColor(Color.argb(95, 20, 20, 24));
                c.drawRect(4.5f * d, 4.5f * d, w - 4.5f * d, h - 4.5f * d, strokePaint);

                textPaint.setTypeface(OT2Theme.serifBold());
                textPaint.setTextSize((fixedHeightDp >= 54 ? 17.5f : 14f) * d);
                textPaint.setLetterSpacing(0.14f);
                textPaint.setTextAlign(Paint.Align.CENTER);
                textPaint.setColor(OT2Theme.TEXT_DARK);
            } else {
                boolean lit = pressed || controllerFocused;
                int fill = lit ? OT2Theme.IVORY
                        : (accentStyle ? Color.argb(230, 42, 36, 30) : Color.argb(215, 24, 24, 28));
                int border = lit ? OT2Theme.IVORY : (accentStyle ? OT2Theme.RULE_STRONG : OT2Theme.RULE_MID);
                OT2Theme.drawSharpPanel(c, paint, strokePaint,
                        0.5f * d, 0.5f * d, w - 0.5f * d, h - 0.5f * d, fill, border, (lit ? 1.5f : 1.0f) * d);

                textPaint.setTypeface(OT2Theme.labelMedium());
                textPaint.setTextSize(11.8f * d);
                textPaint.setLetterSpacing(0.06f);
                textPaint.setTextAlign(Paint.Align.CENTER);
                textPaint.setColor(lit ? OT2Theme.TEXT_DARK : OT2Theme.IVORY);
            }

            Paint.FontMetrics fm = textPaint.getFontMetrics();
            float base = h * 0.5f - (fm.ascent + fm.descent) * 0.5f;
            c.drawText(text != null ? text : "", w * 0.5f, base, textPaint);
        }
    }

    // ---- 4. Unified Dark Settings Sheet & Hairline-Ruled Row ----

    static final class SettingsSheetLayout extends LinearLayout {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        SettingsSheetLayout(Context context) {
            super(context);
            setOrientation(VERTICAL);
            setWillNotDraw(false);
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();
            OT2Theme.drawSharpPanel(c, paint, strokePaint,
                    0, 0, w, h, OT2Theme.SHEET_BG, OT2Theme.RULE_SUBTLE, 1.0f * d);
            // Crisp top & bottom bronze-ivory rules
            paint.setStyle(Paint.Style.FILL);
            paint.setColor(OT2Theme.RULE_MID);
            c.drawRect(0, 0, w, 1.2f * d, paint);
            c.drawRect(0, h - 1.2f * d, w, h, paint);
        }
    }

    static final class RowCardLayout extends LinearLayout {
        private final boolean standaloneBox;
        private boolean highlight = false;
        private boolean controllerFocused = false;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path tmpPath = new Path();

        RowCardLayout(Context context) {
            this(context, false);
        }

        RowCardLayout(Context context, boolean standaloneBox) {
            super(context);
            this.standaloneBox = standaloneBox;
            setOrientation(HORIZONTAL);
            setGravity(Gravity.CENTER_VERTICAL);
            setWillNotDraw(false);
            int pl = OT2Theme.dpx(context, standaloneBox ? 14 : 20);
            int pr = OT2Theme.dpx(context, 14);
            int pv = OT2Theme.dpx(context, 10);
            setPadding(pl, pv, pr, pv);
        }

        void setHighlight(boolean h) {
            if (this.highlight != h) {
                this.highlight = h;
                invalidate();
            }
        }

        void setControllerFocused(boolean focused) {
            if (this.controllerFocused != focused) {
                this.controllerFocused = focused;
                invalidate();
            }
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();

            if (standaloneBox) {
                int fill = highlight ? Color.argb(228, 34, 26, 18) : OT2Theme.SHEET_BG;
                int border = highlight ? OT2Theme.EMBER_WARN : OT2Theme.RULE_MID;
                OT2Theme.drawSharpPanel(c, paint, strokePaint,
                        0.5f * d, 0.5f * d, w - 0.5f * d, h - 0.5f * d, fill, border, 1.0f * d);
                if (highlight) {
                    paint.setStyle(Paint.Style.FILL);
                    paint.setColor(OT2Theme.EMBER_WARN);
                    c.drawRect(1 * d, 1 * d, 4 * d, h - 1 * d, paint);
                }
                return;
            }

            // Inside unified OT2 settings sheet: only focused/highlighted rows glow!
            if (controllerFocused || highlight) {
                OT2Theme.drawLuminousBar(c, paint, 0, 0, w, h,
                        controllerFocused ? 54 : 38, controllerFocused ? 20 : 12, highlight && !controllerFocused);
                paint.setStyle(Paint.Style.FILL);
                paint.setColor(controllerFocused ? OT2Theme.IVORY : OT2Theme.EMBER_WARN);
                c.drawRect(0, 0, 3 * d, h, paint);
                if (controllerFocused) {
                    OT2Theme.drawCursorArrow(c, paint, tmpPath, 7.5f * d, h * 0.5f, 5.5f * d);
                }
            }

            // Razor-thin bottom hairline divider
            paint.setStyle(Paint.Style.FILL);
            paint.setColor(OT2Theme.RULE_SUBTLE);
            c.drawRect(10 * d, h - 0.9f * d, w - 10 * d, h, paint);
        }
    }

    // ---- 5. Clickable Top-Right Spec Badge ----

    static final class SpecBadge extends View {
        private final String key;
        private String val;
        private boolean accent;
        private boolean pressed = false;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        SpecBadge(Context context, String key, String val, boolean accent) {
            super(context);
            this.key = key;
            this.val = val;
            this.accent = accent;
            setClickable(true);
            setFocusable(false);
        }

        void setValue(String v, boolean accent) {
            this.val = v;
            this.accent = accent;
            requestLayout();
            invalidate();
        }

        @Override
        public boolean onTouchEvent(MotionEvent e) {
            if (e.getAction() == MotionEvent.ACTION_DOWN) {
                pressed = true;
                invalidate();
            } else if (e.getAction() == MotionEvent.ACTION_UP || e.getAction() == MotionEvent.ACTION_CANCEL) {
                pressed = false;
                invalidate();
            }
            return super.onTouchEvent(e);
        }

        @Override
        protected void onMeasure(int wSpec, int hSpec) {
            float d = OT2Theme.dp(getContext(), 1f);
            textPaint.setTypeface(OT2Theme.monoBold());
            textPaint.setTextSize(9.5f * d);
            float kw = textPaint.measureText(key);
            textPaint.setTextSize(10.8f * d);
            float vw = textPaint.measureText(val != null ? val : "");
            setMeasuredDimension(Math.round(kw + vw + 22 * d), OT2Theme.dpx(getContext(), 27));
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();
            int fill = pressed ? Color.argb(235, 38, 36, 34) : Color.argb(196, 13, 13, 16);
            int border = accent ? OT2Theme.RULE_STRONG : OT2Theme.RULE_SUBTLE;
            OT2Theme.drawSharpPanel(c, paint, strokePaint,
                    0.5f * d, 0.5f * d, w - 0.5f * d, h - 0.5f * d, fill, border, 0.9f * d);

            textPaint.setTypeface(OT2Theme.monoBold());
            textPaint.setTextAlign(Paint.Align.LEFT);
            textPaint.setTextSize(9.2f * d);
            textPaint.setColor(OT2Theme.TEXT_MUTED);
            Paint.FontMetrics fm1 = textPaint.getFontMetrics();
            c.drawText(key, 8 * d, h * 0.5f - (fm1.ascent + fm1.descent) * 0.5f, textPaint);
            float kw = textPaint.measureText(key);

            textPaint.setTextSize(10.6f * d);
            textPaint.setColor(accent ? OT2Theme.IVORY : OT2Theme.IVORY_SOFT);
            Paint.FontMetrics fm2 = textPaint.getFontMetrics();
            c.drawText(val != null ? val : "", 13 * d + kw, h * 0.5f - (fm2.ascent + fm2.descent) * 0.5f, textPaint);
        }
    }

    // ---- 6. First-Time Setup Progress Strip (Landing Page Only When Needed) ----

    static final class SetupChecklistBar extends View {
        private final String[] labels = new String[4];
        private final boolean[] done = new boolean[4];
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        SetupChecklistBar(Context context) {
            super(context);
        }

        void setSteps(String s0, boolean d0, String s1, boolean d1,
                      String s2, boolean d2, String s3, boolean d3) {
            labels[0] = s0; done[0] = d0;
            labels[1] = s1; done[1] = d1;
            labels[2] = s2; done[2] = d2;
            labels[3] = s3; done[3] = d3;
            invalidate();
        }

        @Override
        protected void onMeasure(int wSpec, int hSpec) {
            setMeasuredDimension(MeasureSpec.getSize(wSpec), OT2Theme.dpx(getContext(), 28));
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();
            OT2Theme.drawSharpPanel(c, paint, strokePaint,
                    0.5f * d, 0.5f * d, w - 0.5f * d, h - 0.5f * d,
                    OT2Theme.SHEET_BG, OT2Theme.RULE_SUBTLE, 0.9f * d);

            float cellW = w / 4f;
            textPaint.setTypeface(OT2Theme.labelMedium());
            textPaint.setTextSize(10.8f * d);
            textPaint.setTextAlign(Paint.Align.CENTER);
            Paint.FontMetrics fm = textPaint.getFontMetrics();
            float base = h * 0.5f - (fm.ascent + fm.descent) * 0.5f;

            for (int i = 0; i < 4; i++) {
                String prefix = done[i] ? "✓ " : "○ ";
                textPaint.setColor(done[i] ? OT2Theme.OK_SAGE : OT2Theme.TEXT_MUTED);
                c.drawText(prefix + (labels[i] != null ? labels[i] : ""), cellW * (i + 0.5f), base, textPaint);
            }
        }
    }

    // ---- 7. Section Header & Wrap-Around Sub-Tab Bar ----

    static final class SectionHeaderView extends View {
        private final String title;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        SectionHeaderView(Context context, String title) {
            super(context);
            this.title = title;
        }

        @Override
        protected void onMeasure(int wSpec, int hSpec) {
            setMeasuredDimension(MeasureSpec.getSize(wSpec), OT2Theme.dpx(getContext(), 40));
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();

            textPaint.setTypeface(OT2Theme.serifBold());
            textPaint.setTextSize(17.5f * d);
            textPaint.setLetterSpacing(0.10f);
            textPaint.setColor(OT2Theme.IVORY);
            Paint.FontMetrics fm = textPaint.getFontMetrics();
            c.drawText(title, 2 * d, h * 0.44f - (fm.ascent + fm.descent) * 0.5f, textPaint);

            paint.setStyle(Paint.Style.FILL);
            paint.setShader(new LinearGradient(0, 0, w, 0,
                    OT2Theme.RULE_STRONG, Color.TRANSPARENT, Shader.TileMode.CLAMP));
            c.drawRect(0, h - 2f * d, w, h - 1f * d, paint);
            paint.setShader(null);
        }
    }

    static final class SubTabBar extends View {
        interface OnSubTabListener {
            void onPick(int index);
        }

        private final String[] labels;
        private int selected;
        private boolean controllerFocused = false;
        private final OnSubTabListener listener;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final float[] cellLefts;
        private final float[] cellRights;

        SubTabBar(Context context, String[] labels, int initial, OnSubTabListener listener) {
            super(context);
            this.labels = labels;
            this.selected = initial;
            this.listener = listener;
            this.cellLefts = new float[labels.length];
            this.cellRights = new float[labels.length];
            setClickable(true);
        }

        void setSelectedIndex(int idx) {
            if (idx >= 0 && idx < labels.length && this.selected != idx) {
                this.selected = idx;
                invalidate();
            }
        }

        void setControllerFocused(boolean focused) {
            if (this.controllerFocused != focused) {
                this.controllerFocused = focused;
                invalidate();
            }
        }

        @Override
        protected void onMeasure(int wSpec, int hSpec) {
            float d = OT2Theme.dp(getContext(), 1f);
            textPaint.setTypeface(OT2Theme.labelMedium());
            textPaint.setTextSize(11.5f * d);
            float total = 24 * d; // space for subtle wrap chevrons when focused
            for (String s : labels) {
                total += textPaint.measureText(s) + 22 * d;
            }
            setMeasuredDimension(Math.round(total), OT2Theme.dpx(getContext(), 30));
        }

        @Override
        public boolean onTouchEvent(MotionEvent e) {
            if (e.getAction() == MotionEvent.ACTION_UP) {
                float x = e.getX();
                for (int i = 0; i < labels.length; i++) {
                    if (x >= cellLefts[i] && x <= cellRights[i]) {
                        if (i != selected) {
                            selected = i;
                            OT2Feedback.tab(getContext());
                            invalidate();
                            if (listener != null) listener.onPick(i);
                        }
                        return true;
                    }
                }
            }
            return true;
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();

            if (controllerFocused) {
                OT2Theme.drawSharpPanel(c, paint, strokePaint,
                        0.5f * d, 0.5f * d, w - 0.5f * d, h - 0.5f * d,
                        Color.argb(215, 24, 24, 28), OT2Theme.IVORY, 1.3f * d);
            }

            textPaint.setTypeface(OT2Theme.labelMedium());
            textPaint.setTextSize(11.5f * d);
            Paint.FontMetrics fm = textPaint.getFontMetrics();
            float base = h * 0.5f - (fm.ascent + fm.descent) * 0.5f;

            float x = 12 * d;
            if (controllerFocused) {
                textPaint.setTextAlign(Paint.Align.CENTER);
                textPaint.setColor(OT2Theme.EMBER);
                c.drawText("‹", 6 * d, base, textPaint);
                c.drawText("›", w - 6 * d, base, textPaint);
            }

            for (int i = 0; i < labels.length; i++) {
                float cw = textPaint.measureText(labels[i]) + 22 * d;
                cellLefts[i] = x;
                cellRights[i] = x + cw;
                boolean act = (i == selected);
                if (act) {
                    paint.setStyle(Paint.Style.FILL);
                    paint.setColor(controllerFocused ? OT2Theme.IVORY : Color.argb(56, 236, 230, 214));
                    c.drawRect(x + 1 * d, 3 * d, x + cw - 1 * d, h - 3 * d, paint);
                    if (!controllerFocused) {
                        paint.setColor(OT2Theme.IVORY);
                        c.drawRect(x + 1 * d, h - 3.5f * d, x + cw - 1 * d, h - 2 * d, paint);
                    }
                }
                textPaint.setTextAlign(Paint.Align.CENTER);
                textPaint.setColor(act
                        ? (controllerFocused ? OT2Theme.TEXT_DARK : OT2Theme.IVORY)
                        : OT2Theme.TEXT_MUTED);
                c.drawText(labels[i], x + cw * 0.5f, base, textPaint);
                x += cw;
            }
        }
    }

    // ---- 8. Sharp Inline Segmented Control (Full Wrap-Around on Controller Step!) ----

    static final class SegmentedControl extends View {
        interface OnPickListener {
            void onPick(int index);
        }

        private final String[] labels;
        private int selected;
        private final boolean autoZeroMode;
        private boolean controllerFocused = false;
        private final OnPickListener listener;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        SegmentedControl(Context context, String[] labels, int initial, boolean autoZeroMode,
                         OnPickListener listener) {
            super(context);
            this.labels = labels;
            this.selected = Math.max(0, Math.min(labels.length - 1, initial));
            this.autoZeroMode = autoZeroMode;
            this.listener = listener;
            setClickable(true);
        }

        void setSelectedIndex(int idx) {
            if (idx >= 0 && idx < labels.length && this.selected != idx) {
                this.selected = idx;
                invalidate();
            }
        }

        void setControllerFocused(boolean focused) {
            if (this.controllerFocused != focused) {
                this.controllerFocused = focused;
                invalidate();
            }
        }

        /** Moves left/right with clean wrap-around (never blocked at edges). */
        void step(int dir) {
            if (!isEnabled() || labels.length <= 1) return;
            selected = (selected + dir + labels.length) % labels.length;
            OT2Feedback.tick(getContext());
            invalidate();
            if (listener != null) listener.onPick(selected);
        }

        void cycle() {
            step(1);
        }

        @Override
        protected void onMeasure(int wSpec, int hSpec) {
            float d = OT2Theme.dp(getContext(), 1f);
            textPaint.setTypeface(OT2Theme.labelMedium());
            textPaint.setTextSize((labels.length >= 5 ? 10.8f : 11.4f) * d);
            float maxCell = 42 * d;
            for (String s : labels) {
                float w = textPaint.measureText(s) + (labels.length >= 5 ? 14 : 20) * d;
                if (w > maxCell) maxCell = w;
            }
            int totalW = Math.round(maxCell * labels.length + 4 * d);
            int maxAvail = MeasureSpec.getSize(wSpec);
            if (MeasureSpec.getMode(wSpec) == MeasureSpec.AT_MOST && totalW > maxAvail) {
                totalW = maxAvail;
            }
            setMeasuredDimension(totalW, OT2Theme.dpx(getContext(), 32));
        }

        @Override
        public boolean onTouchEvent(MotionEvent e) {
            if (!isEnabled()) return false;
            if (e.getAction() == MotionEvent.ACTION_UP) {
                int w = getWidth();
                if (w <= 0) return true;
                int idx = (int) ((e.getX() / w) * labels.length);
                idx = Math.max(0, Math.min(labels.length - 1, idx));
                if (idx != selected) {
                    selected = idx;
                    OT2Feedback.click(getContext());
                    invalidate();
                    if (listener != null) listener.onPick(idx);
                }
            }
            return true;
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();
            int n = labels.length;
            if (n <= 0) return;

            OT2Theme.drawSharpPanel(c, paint, strokePaint,
                    0.5f * d, 0.5f * d, w - 0.5f * d, h - 0.5f * d,
                    OT2Theme.CHANNEL_BG,
                    controllerFocused ? OT2Theme.IVORY : OT2Theme.RULE_MID,
                    (controllerFocused ? 1.4f : 0.9f) * d);

            float innerL = 2 * d;
            float innerW = w - 4 * d;
            float cellW = innerW / n;

            textPaint.setTypeface(OT2Theme.labelMedium());
            textPaint.setTextSize((n >= 5 ? 10.6f : 11.4f) * d);
            textPaint.setTextAlign(Paint.Align.CENTER);
            Paint.FontMetrics fm = textPaint.getFontMetrics();
            float base = h * 0.5f - (fm.ascent + fm.descent) * 0.5f;

            for (int i = 0; i < n; i++) {
                float cl = innerL + i * cellW;
                float cr = cl + cellW;
                boolean act = (i == selected);
                if (act) {
                    boolean isAuto = autoZeroMode && (i == 0);
                    int fill = autoZeroMode
                            ? (isAuto ? OT2Theme.AUTO_FILL : OT2Theme.OVERRIDE_FILL)
                            : OT2Theme.IVORY;
                    paint.setStyle(Paint.Style.FILL);
                    paint.setColor(fill);
                    c.drawRect(cl, 2 * d, cr, h - 2 * d, paint);
                    textPaint.setColor(autoZeroMode ? OT2Theme.IVORY : OT2Theme.TEXT_DARK);
                } else {
                    textPaint.setColor(OT2Theme.TEXT_MUTED);
                }
                c.drawText(labels[i], (cl + cr) * 0.5f, base, textPaint);
            }
        }
    }

    // ---- 9. Clean Adaptive Controller Hint Bar ----

    static final class ControllerHintBar extends View {
        private String[] leftKeys = new String[0];
        private String[] leftLabels = new String[0];
        private String[] rightKeys = new String[0];
        private String[] rightLabels = new String[0];
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint strokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        ControllerHintBar(Context context) {
            super(context);
        }

        void setSplitHints(String[] lk, String[] ll, String[] rk, String[] rl) {
            this.leftKeys = lk;
            this.leftLabels = ll;
            this.rightKeys = rk;
            this.rightLabels = rl;
            invalidate();
        }

        @Override
        protected void onDraw(Canvas c) {
            float d = OT2Theme.dp(getContext(), 1f);
            float w = getWidth(), h = getHeight();
            OT2Theme.drawSharpPanel(c, paint, strokePaint,
                    0, 0, w, h, Color.argb(188, 11, 11, 14), OT2Theme.RULE_SUBTLE, 0.9f * d);

            float lx = 10 * d;
            for (int i = 0; i < leftKeys.length; i++) {
                lx += drawHintPair(c, lx, h, leftKeys[i], leftLabels[i], d) + 14 * d;
            }
            float rx = w - 10 * d;
            for (int i = rightKeys.length - 1; i >= 0; i--) {
                float pw = measureHintPair(rightKeys[i], rightLabels[i], d);
                rx -= pw;
                drawHintPair(c, rx, h, rightKeys[i], rightLabels[i], d);
                rx -= 14 * d;
            }
        }

        private float measureHintPair(String key, String lbl, float d) {
            textPaint.setTypeface(OT2Theme.monoBold());
            textPaint.setTextSize(9.5f * d);
            float kw = textPaint.measureText(key) + 10 * d;
            textPaint.setTypeface(OT2Theme.labelMedium());
            textPaint.setTextSize(10f * d);
            return kw + 5 * d + textPaint.measureText(lbl);
        }

        private float drawHintPair(Canvas c, float x, float h, String key, String lbl, float d) {
            textPaint.setTypeface(OT2Theme.monoBold());
            textPaint.setTextSize(9.5f * d);
            float kw = textPaint.measureText(key) + 10 * d;
            OT2Theme.drawSharpPanel(c, paint, strokePaint,
                    x, 4 * d, x + kw, h - 4 * d,
                    Color.argb(225, 32, 30, 28), OT2Theme.RULE_MID, 0.85f * d);
            textPaint.setTextAlign(Paint.Align.CENTER);
            textPaint.setColor(OT2Theme.IVORY);
            Paint.FontMetrics fm1 = textPaint.getFontMetrics();
            c.drawText(key, x + kw * 0.5f, h * 0.5f - (fm1.ascent + fm1.descent) * 0.5f, textPaint);

            textPaint.setTypeface(OT2Theme.labelMedium());
            textPaint.setTextSize(10f * d);
            textPaint.setTextAlign(Paint.Align.LEFT);
            textPaint.setColor(OT2Theme.TEXT_MUTED);
            Paint.FontMetrics fm2 = textPaint.getFontMetrics();
            c.drawText(lbl, x + kw + 5 * d, h * 0.5f - (fm2.ascent + fm2.descent) * 0.5f, textPaint);
            return kw + 5 * d + textPaint.measureText(lbl);
        }
    }

    // ---- 10. Cold-Start Compass & Twin Stage Curtain Intro (~880ms, P5R-inspired craft) ----

    static final class IntroOverlayView extends View {
        private float progress = 0f;
        private boolean started = false;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path starPath = new Path();
        private final Path pillarPath = new Path();
        private ValueAnimator anim;

        IntroOverlayView(Context context) {
            super(context);
        }

        void play() {
            if (started) return;
            started = true;
            if (anim != null) anim.cancel();
            progress = 0f;
            anim = ValueAnimator.ofFloat(0f, 1f);
            anim.setDuration(880);
            anim.setInterpolator(new LinearInterpolator());
            anim.addUpdateListener(new ValueAnimator.AnimatorUpdateListener() {
                @Override
                public void onAnimationUpdate(ValueAnimator a) {
                    progress = (Float) a.getAnimatedValue();
                    invalidate();
                }
            });
            anim.addListener(new AnimatorListenerAdapter() {
                @Override
                public void onAnimationEnd(Animator animation) {
                    setVisibility(View.GONE);
                    if (getParent() instanceof ViewGroup) {
                        ((ViewGroup) getParent()).removeView(IntroOverlayView.this);
                    }
                }
            });
            anim.start();
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            if (w <= 0 || h <= 0) return;
            float d = OT2Theme.dp(getContext(), 1f);
            float cx = w * 0.5f;
            float cy = h * 0.5f;

            // Phase 2: twin stage curtains part smoothly left and right (t = 0.50 -> 1.0)
            float partRaw = Math.max(0f, Math.min(1f, (progress - 0.50f) / 0.50f));
            float partEase = partRaw * partRaw * (1.85f - 0.85f * partRaw);
            if (partEase > 1f) partEase = 1f;
            float slide = (w * 0.54f) * partEase;

            // Left dark curtain
            paint.setStyle(Paint.Style.FILL);
            paint.setColor(OT2Theme.INK_VOID);
            c.drawRect(-slide, 0, cx - slide, h, paint);
            // Right dark curtain
            c.drawRect(cx + slide, 0, w + slide, h, paint);

            // Crisp ivory + muted bronze curtain trim once parting begins
            if (partRaw > 0.001f) {
                paint.setColor(OT2Theme.RULE_MID);
                c.drawRect(cx - slide - 4f * d, 0, cx - slide - 2f * d, h, paint);
                c.drawRect(cx + slide + 2f * d, 0, cx + slide + 4f * d, h, paint);
                paint.setColor(OT2Theme.IVORY);
                c.drawRect(cx - slide - 1.4f * d, 0, cx - slide, h, paint);
                c.drawRect(cx + slide, 0, cx + slide + 1.4f * d, h, paint);
            }

            // Razor-thin vertical ivory glint seam right before curtains part (t = 0.42 -> 0.54)
            if (progress >= 0.42f && progress <= 0.54f) {
                float f = 1f - Math.abs((progress - 0.48f) / 0.06f);
                int a = Math.round(235 * Math.max(0f, Math.min(1f, f)));
                paint.setStyle(Paint.Style.STROKE);
                paint.setStrokeWidth(2.2f * d);
                paint.setColor(Color.argb(a, 236, 230, 214));
                c.drawLine(cx, 0, cx, h, paint);
            }

            // Center 8-Pointed Octopath Compass Rose + Roman II medallion (t = 0.0 -> 0.62)
            if (progress < 0.62f) {
                float alpha;
                float scale;
                float needleDeg;
                if (progress < 0.22f) {
                    float u = progress / 0.22f;
                    float ease = 1f - (1f - u) * (1f - u);
                    scale = 0.76f + 0.27f * ease;
                    alpha = Math.min(1f, u * 1.5f);
                    needleDeg = -28f * (1f - ease);
                } else if (progress < 0.46f) {
                    float u = Math.min(1f, (progress - 0.22f) / 0.14f);
                    scale = 1.03f - 0.03f * u;
                    alpha = 1f;
                    needleDeg = 0f;
                } else {
                    float u = (progress - 0.46f) / 0.16f;
                    scale = 1.0f + 0.12f * u;
                    alpha = Math.max(0f, 1f - u);
                    needleDeg = 0f;
                }

                int a = Math.round(255 * alpha);
                float rOuter = Math.min(w, h) * 0.22f;
                c.save();
                c.translate(cx, cy);
                c.scale(scale, scale);

                // Outer degree rings
                paint.setStyle(Paint.Style.STROKE);
                paint.setStrokeWidth(1.4f * d);
                paint.setColor(Color.argb(Math.round(a * 0.85f), 212, 200, 174));
                c.drawCircle(0, 0, rOuter, paint);
                paint.setStrokeWidth(0.9f * d);
                paint.setColor(Color.argb(Math.round(a * 0.55f), 182, 172, 150));
                c.drawCircle(0, 0, rOuter * 0.86f, paint);

                // Rotating 8-point compass rose settling dead North
                c.save();
                c.rotate(needleDeg);
                drawCompassStar(c, rOuter * 0.98f, rOuter * 0.15f, 0f,
                        Color.argb(a, 236, 230, 214), Color.argb(a, 118, 108, 92));
                drawCompassStar(c, rOuter * 0.74f, rOuter * 0.11f, 45f,
                        Color.argb(a, 196, 176, 138), Color.argb(a, 78, 70, 58));
                c.restore();

                // Center charcoal medallion + crimson/ivory Roman II
                float rInner = rOuter * 0.46f;
                paint.setStyle(Paint.Style.FILL);
                paint.setColor(Color.argb(a, 13, 13, 16));
                c.drawCircle(0, 0, rInner, paint);
                paint.setStyle(Paint.Style.STROKE);
                paint.setStrokeWidth(1.4f * d);
                paint.setColor(Color.argb(a, 236, 230, 214));
                c.drawCircle(0, 0, rInner, paint);

                // Roman II pillars
                float pH = rInner * 1.05f;
                float pW = rInner * 0.24f;
                float gap = rInner * 0.18f;
                paint.setStyle(Paint.Style.FILL);
                paint.setColor(Color.argb(a, 176, 54, 44));
                drawRomanBar(c, -gap - pW * 0.5f, -pH * 0.5f, pH * 0.5f, pW);
                drawRomanBar(c, gap + pW * 0.5f, -pH * 0.5f, pH * 0.5f, pW);
                c.restore();
            }
        }

        private void drawCompassStar(Canvas c, float len, float halfW, float startDeg, int litCol, int darkCol) {
            paint.setStyle(Paint.Style.FILL);
            for (int i = 0; i < 4; i++) {
                double a = Math.toRadians(startDeg + i * 90.0 - 90.0);
                double lA = a - Math.PI * 0.5;
                double rA = a + Math.PI * 0.5;
                float tx = (float) Math.cos(a) * len;
                float ty = (float) Math.sin(a) * len;
                float lx = (float) Math.cos(lA) * halfW;
                float ly = (float) Math.sin(lA) * halfW;
                float rx = (float) Math.cos(rA) * halfW;
                float ry = (float) Math.sin(rA) * halfW;

                starPath.reset();
                starPath.moveTo(0, 0);
                starPath.lineTo(tx, ty);
                starPath.lineTo(lx, ly);
                starPath.close();
                paint.setColor(litCol);
                c.drawPath(starPath, paint);

                starPath.reset();
                starPath.moveTo(0, 0);
                starPath.lineTo(tx, ty);
                starPath.lineTo(rx, ry);
                starPath.close();
                paint.setColor(darkCol);
                c.drawPath(starPath, paint);
            }
        }

        private void drawRomanBar(Canvas c, float cx, float top, float bot, float w) {
            float sw = w * 0.85f;
            float stem = w * 0.44f;
            float sh = (bot - top) * 0.12f;
            pillarPath.reset();
            pillarPath.moveTo(cx - sw, top);
            pillarPath.lineTo(cx + sw, top);
            pillarPath.lineTo(cx + sw, top + sh);
            pillarPath.lineTo(cx + stem, top + sh * 1.45f);
            pillarPath.lineTo(cx + stem, bot - sh * 1.45f);
            pillarPath.lineTo(cx + sw, bot - sh);
            pillarPath.lineTo(cx + sw, bot);
            pillarPath.lineTo(cx - sw, bot);
            pillarPath.lineTo(cx - sw, bot - sh);
            pillarPath.lineTo(cx - stem, bot - sh * 1.45f);
            pillarPath.lineTo(cx - stem, top + sh * 1.45f);
            pillarPath.lineTo(cx - sw, top + sh);
            pillarPath.close();
            c.drawPath(pillarPath, paint);
        }
    }

    // ---- 11. Matching Twin Curtain Launch Close Overlay (on PLAY) ----

    static final class LaunchOverlayView extends View {
        private float progress = 0f;
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);

        LaunchOverlayView(Context context) {
            super(context);
            setClickable(true);
        }

        void play(final Runnable onDone) {
            ValueAnimator a = ValueAnimator.ofFloat(0f, 1f);
            a.setDuration(210);
            a.setInterpolator(new DecelerateInterpolator(1.5f));
            a.addUpdateListener(new ValueAnimator.AnimatorUpdateListener() {
                @Override
                public void onAnimationUpdate(ValueAnimator anim) {
                    progress = (Float) anim.getAnimatedValue();
                    invalidate();
                }
            });
            a.addListener(new AnimatorListenerAdapter() {
                @Override
                public void onAnimationEnd(Animator animation) {
                    if (onDone != null) onDone.run();
                }
            });
            a.start();
        }

        @Override
        protected void onDraw(Canvas c) {
            float w = getWidth(), h = getHeight();
            if (w <= 0 || h <= 0) return;
            float d = OT2Theme.dp(getContext(), 1f);
            float halfW = (w * 0.5f + 2 * d) * progress;

            paint.setStyle(Paint.Style.FILL);
            paint.setColor(OT2Theme.INK_VOID);
            c.drawRect(0, 0, halfW, h, paint);
            c.drawRect(w - halfW, 0, w, h, paint);

            paint.setColor(OT2Theme.IVORY);
            c.drawRect(halfW - 1.5f * d, 0, halfW, h, paint);
            c.drawRect(w - halfW, 0, w - halfW + 1.5f * d, h, paint);
        }
    }

    // ---- 12. Authentic Sharp-Cornered OT2 Modal Dialogs (Full Controller Support) ----

    static Dialog createStyledDialog(Context ctx) {
        Dialog dlg = new Dialog(ctx);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);
        if (dlg.getWindow() != null) {
            dlg.getWindow().setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            dlg.getWindow().addFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
            dlg.getWindow().setDimAmount(0.76f);
        }
        return dlg;
    }

    static LinearLayout createModalBox(final Context ctx) {
        LinearLayout box = new LinearLayout(ctx) {
            final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
            final Paint sp = new Paint(Paint.ANTI_ALIAS_FLAG);
            @Override
            protected void onDraw(Canvas c) {
                float d = OT2Theme.dp(ctx, 1f);
                OT2Theme.drawSharpPanel(c, p, sp,
                        0.5f * d, 0.5f * d, getWidth() - 0.5f * d, getHeight() - 0.5f * d,
                        OT2Theme.MODAL_BG, OT2Theme.RULE_STRONG, 1.2f * d);
                p.setStyle(Paint.Style.STROKE);
                p.setStrokeWidth(0.8f * d);
                p.setColor(OT2Theme.RULE_SUBTLE);
                c.drawRect(4.5f * d, 4.5f * d, getWidth() - 4.5f * d, getHeight() - 4.5f * d, p);
            }
        };
        box.setOrientation(LinearLayout.VERTICAL);
        box.setWillNotDraw(false);
        int pad = OT2Theme.dpx(ctx, 20);
        box.setPadding(pad, pad, pad, pad);
        return box;
    }

    static void showMessageDialog(final Context ctx, String title, String message,
                                  String posLabel, final Runnable onPos,
                                  String midLabel, final Runnable onMid,
                                  String negLabel) {
        final Dialog dlg = createStyledDialog(ctx);
        LinearLayout box = createModalBox(ctx);

        TextView tvTitle = new TextView(ctx);
        tvTitle.setText(title);
        tvTitle.setTypeface(OT2Theme.serifBold());
        tvTitle.setTextSize(16.5f);
        tvTitle.setLetterSpacing(0.06f);
        tvTitle.setTextColor(OT2Theme.IVORY);
        box.addView(tvTitle);

        View rule = new View(ctx);
        rule.setBackgroundColor(OT2Theme.RULE_MID);
        LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, OT2Theme.dpx(ctx, 1));
        rLp.topMargin = OT2Theme.dpx(ctx, 8);
        box.addView(rule, rLp);

        TextView tvMsg = new TextView(ctx);
        tvMsg.setText(message);
        tvMsg.setTypeface(OT2Theme.bodyRegular());
        tvMsg.setTextSize(13.5f);
        tvMsg.setTextColor(OT2Theme.IVORY_SOFT);
        tvMsg.setPadding(0, OT2Theme.dpx(ctx, 12), 0, OT2Theme.dpx(ctx, 18));
        box.addView(tvMsg);

        LinearLayout btnBar = new LinearLayout(ctx);
        btnBar.setOrientation(LinearLayout.HORIZONTAL);
        btnBar.setGravity(Gravity.END);

        final List<ActionButton> btns = new ArrayList<>();
        if (negLabel != null) {
            ActionButton neg = new ActionButton(ctx, negLabel, false, 34);
            neg.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    OT2Feedback.cancel(ctx);
                    dlg.dismiss();
                }
            });
            btnBar.addView(neg);
            btns.add(neg);
        }
        if (midLabel != null) {
            ActionButton mid = new ActionButton(ctx, midLabel, false, 34);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, OT2Theme.dpx(ctx, 34));
            if (!btns.isEmpty()) lp.leftMargin = OT2Theme.dpx(ctx, 8);
            mid.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    dlg.dismiss();
                    if (onMid != null) onMid.run();
                }
            });
            btnBar.addView(mid, lp);
            btns.add(mid);
        }
        if (posLabel != null) {
            ActionButton pos = new ActionButton(ctx, posLabel, false, 34);
            pos.setAccentStyle(true);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, OT2Theme.dpx(ctx, 34));
            if (!btns.isEmpty()) lp.leftMargin = OT2Theme.dpx(ctx, 8);
            pos.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    dlg.dismiss();
                    if (onPos != null) onPos.run();
                }
            });
            btnBar.addView(pos, lp);
            btns.add(pos);
        }

        box.addView(btnBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Full controller D-pad Left/Right + Confirm + Back support inside message dialogs
        final int[] focused = { Math.max(0, btns.size() - 1) };
        if (sControllerMode && !btns.isEmpty()) {
            btns.get(focused[0]).setControllerFocused(true);
        }
        dlg.setOnKeyListener(new android.content.DialogInterface.OnKeyListener() {
            @Override
            public boolean onKey(android.content.DialogInterface d, int keyCode, KeyEvent event) {
                if (event.getAction() != KeyEvent.ACTION_DOWN) return false;
                if ((keyCode == KeyEvent.KEYCODE_DPAD_LEFT || keyCode == KeyEvent.KEYCODE_DPAD_RIGHT)
                        && btns.size() > 1) {
                    btns.get(focused[0]).setControllerFocused(false);
                    int dir = (keyCode == KeyEvent.KEYCODE_DPAD_RIGHT) ? 1 : -1;
                    focused[0] = (focused[0] + dir + btns.size()) % btns.size();
                    btns.get(focused[0]).setControllerFocused(true);
                    OT2Feedback.tick(ctx);
                    return true;
                }
                if (isConfirmKey(keyCode) && !btns.isEmpty()) {
                    btns.get(focused[0]).performClick();
                    return true;
                }
                if (isBackKey(keyCode)) {
                    OT2Feedback.cancel(ctx);
                    dlg.dismiss();
                    return true;
                }
                return false;
            }
        });

        dlg.setContentView(box);
        if (dlg.getWindow() != null) {
            dlg.getWindow().setLayout(OT2Theme.dpx(ctx, 430), ViewGroup.LayoutParams.WRAP_CONTENT);
        }
        dlg.show();
    }

    static void showPickerDialog(final Context ctx, String title, final String[] items,
                                 final int currentIdx, final SegmentedControl.OnPickListener onPick) {
        final Dialog dlg = createStyledDialog(ctx);
        LinearLayout box = createModalBox(ctx);

        TextView tvTitle = new TextView(ctx);
        tvTitle.setText(title);
        tvTitle.setTypeface(OT2Theme.serifBold());
        tvTitle.setTextSize(16.5f);
        tvTitle.setLetterSpacing(0.06f);
        tvTitle.setTextColor(OT2Theme.IVORY);
        box.addView(tvTitle);

        View rule = new View(ctx);
        rule.setBackgroundColor(OT2Theme.RULE_MID);
        LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, OT2Theme.dpx(ctx, 1));
        rLp.topMargin = OT2Theme.dpx(ctx, 8);
        rLp.bottomMargin = OT2Theme.dpx(ctx, 8);
        box.addView(rule, rLp);

        final ScrollView scroll = new ScrollView(ctx);
        LinearLayout list = new LinearLayout(ctx);
        list.setOrientation(LinearLayout.VERTICAL);

        final RowCardLayout[] rows = new RowCardLayout[items.length];
        final int[] focused = { Math.max(0, Math.min(items.length - 1, currentIdx)) };

        for (int i = 0; i < items.length; i++) {
            final int idx = i;
            RowCardLayout row = new RowCardLayout(ctx, false);
            row.setPadding(OT2Theme.dpx(ctx, 20), OT2Theme.dpx(ctx, 10), OT2Theme.dpx(ctx, 14), OT2Theme.dpx(ctx, 10));
            row.setControllerFocused(i == focused[0]);

            TextView tv = new TextView(ctx);
            tv.setText((i == currentIdx ? "✓  " : "    ") + items[i]);
            tv.setTypeface(i == currentIdx ? OT2Theme.labelMedium() : OT2Theme.bodyRegular());
            tv.setTextSize(14f);
            tv.setTextColor(i == currentIdx ? OT2Theme.IVORY : OT2Theme.IVORY_SOFT);
            row.addView(tv, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

            row.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    OT2Feedback.click(ctx);
                    dlg.dismiss();
                    if (onPick != null) onPick.onPick(idx);
                }
            });
            list.addView(row, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            rows[i] = row;
        }
        scroll.addView(list);
        box.addView(scroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, OT2Theme.dpx(ctx, 224)));

        dlg.setOnKeyListener(new android.content.DialogInterface.OnKeyListener() {
            @Override
            public boolean onKey(android.content.DialogInterface d, int keyCode, KeyEvent event) {
                if (event.getAction() != KeyEvent.ACTION_DOWN) return false;
                if (keyCode == KeyEvent.KEYCODE_DPAD_UP || keyCode == KeyEvent.KEYCODE_DPAD_DOWN) {
                    int dir = (keyCode == KeyEvent.KEYCODE_DPAD_DOWN) ? 1 : -1;
                    rows[focused[0]].setControllerFocused(false);
                    focused[0] = (focused[0] + dir + rows.length) % rows.length;
                    rows[focused[0]].setControllerFocused(true);
                    final View target = rows[focused[0]];
                    scroll.post(new Runnable() {
                        @Override
                        public void run() {
                            int y = Math.max(0, target.getTop() - scroll.getHeight() / 2 + target.getHeight() / 2);
                            scroll.smoothScrollTo(0, y);
                        }
                    });
                    OT2Feedback.tick(ctx);
                    return true;
                }
                if (isConfirmKey(keyCode)) {
                    OT2Feedback.click(ctx);
                    dlg.dismiss();
                    if (onPick != null) onPick.onPick(focused[0]);
                    return true;
                }
                if (isBackKey(keyCode)) {
                    OT2Feedback.cancel(ctx);
                    dlg.dismiss();
                    return true;
                }
                return false;
            }
        });

        dlg.setContentView(box);
        if (dlg.getWindow() != null) {
            dlg.getWindow().setLayout(OT2Theme.dpx(ctx, 380), ViewGroup.LayoutParams.WRAP_CONTENT);
        }
        dlg.show();
    }
}
