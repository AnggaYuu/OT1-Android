package io.github.octopath1recomp;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.DialogInterface;
import android.text.InputFilter;
import android.text.InputType;
import android.view.KeyEvent;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.TextView;

public final class SwkbdHelper {
    private static native void nativeOnSwkbdResult(boolean ok, String text);

    public static void show(final Activity activity, final String title, final String hint,
                            final String initial, final int maxLen) {
        if (activity == null) {
            nativeOnSwkbdResult(false, "");
            return;
        }
        activity.runOnUiThread(new Runnable() {
            @Override
            public void run() {
                final EditText edit = new EditText(activity);
                edit.setSingleLine(true);
                edit.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
                edit.setImeOptions(EditorInfo.IME_ACTION_DONE);
                if (hint != null && !hint.isEmpty()) {
                    edit.setHint(hint);
                }
                if (initial != null && !initial.isEmpty()) {
                    edit.setText(initial);
                    edit.setSelection(initial.length());
                }
                if (maxLen > 0) {
                    edit.setFilters(new InputFilter[]{new InputFilter.LengthFilter(maxLen)});
                }

                FrameLayout box = new FrameLayout(activity);
                int pad = (int) (20 * activity.getResources().getDisplayMetrics().density);
                box.setPadding(pad, pad / 2, pad, 0);
                box.addView(edit);

                final boolean[] replied = {false};
                AlertDialog.Builder b = new AlertDialog.Builder(
                        activity, android.R.style.Theme_DeviceDefault_Dialog_Alert);
                b.setTitle((title != null && !title.isEmpty()) ? title : "Enter Name");
                b.setView(box);
                b.setCancelable(true);
                b.setPositiveButton("OK", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface d, int w) {
                        if (!replied[0]) {
                            replied[0] = true;
                            nativeOnSwkbdResult(true, edit.getText().toString());
                        }
                    }
                });
                b.setNegativeButton("Cancel", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface d, int w) {
                        if (!replied[0]) {
                            replied[0] = true;
                            nativeOnSwkbdResult(false, "");
                        }
                    }
                });
                b.setOnCancelListener(new DialogInterface.OnCancelListener() {
                    @Override
                    public void onCancel(DialogInterface d) {
                        if (!replied[0]) {
                            replied[0] = true;
                            nativeOnSwkbdResult(false, "");
                        }
                    }
                });

                final AlertDialog dlg = b.create();
                edit.setOnEditorActionListener(new TextView.OnEditorActionListener() {
                    @Override
                    public boolean onEditorAction(TextView v, int actionId, KeyEvent event) {
                        boolean isEnter = event != null && event.getKeyCode() == KeyEvent.KEYCODE_ENTER
                                && event.getAction() == KeyEvent.ACTION_DOWN;
                        if (actionId == EditorInfo.IME_ACTION_DONE || actionId == EditorInfo.IME_ACTION_GO
                                || actionId == EditorInfo.IME_ACTION_SEND || isEnter) {
                            if (!replied[0]) {
                                replied[0] = true;
                                nativeOnSwkbdResult(true, edit.getText().toString());
                            }
                            dlg.dismiss();
                            return true;
                        }
                        return false;
                    }
                });
                if (dlg.getWindow() != null) {
                    dlg.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);
                }
                dlg.show();
                edit.requestFocus();
            }
        });
    }
}
