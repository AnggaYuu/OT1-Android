package io.github.octopath1recomp;

import android.content.ContentResolver;
import android.database.Cursor;
import android.net.Uri;
import android.os.Environment;
import android.provider.DocumentsContract;
import android.provider.DocumentsContract.Document;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

/**
 * The game's saves, imported and exported from the home screen. They live in Internal storage/Octopath Traveler
 * II/user/save as on the Switch. An import takes a ZIP or a folder (as JKSV or Checkpoint export a Switch save,
 * or as another player's export), copies the current saves to user/save_backup_<date> first, then writes the imported
 * files over them. An export writes Download/OT2-saves-<date>.zip, which imports back as is.
 */
final class SaveFiles {
    static final long MAX_BYTES = 256L << 20;  // a save is a few MB at most: anything bigger is not one

    /** What an import did: files written and the backup folder (null: there was nothing to keep). */
    static final class Result {
        int files;
        String backup;
    }

    private SaveFiles() {}

    static File saveDir() { return new File(Launcher.dataDir(), "user/save"); }

    static String stamp() { return new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date()); }

    /** Strip optional leading "save/" wrapper from exported ZIPs/folders, and reject unsafe paths. */
    static String sanitizeRel(String rawPath, boolean stripSavePrefix) {
        String p = rawPath.replace('\\', '/');
        while (p.startsWith("/")) p = p.substring(1);
        if (stripSavePrefix && p.startsWith("save/")) p = p.substring("save/".length());
        if (p.isEmpty() || p.endsWith("/")) return null;
        if (p.contains("..") || p.startsWith("__MACOSX/") || p.contains("/__MACOSX/")) return null;
        String base = p.substring(p.lastIndexOf('/') + 1);
        if (base.isEmpty() || base.equals(".DS_Store") || base.startsWith("._")) return null;
        return p;
    }

    static boolean allUnderSave(List<String> paths) {
        boolean any = false;
        for (String raw : paths) {
            String p = raw.replace('\\', '/');
            while (p.startsWith("/")) p = p.substring(1);
            if (p.isEmpty() || p.startsWith("__MACOSX/") || p.endsWith(".DS_Store")) continue;
            any = true;
            if (!p.startsWith("save/")) return false;
        }
        return any;
    }

    static void copy(InputStream in, OutputStream out) throws IOException {
        byte[] buf = new byte[1 << 16];
        for (int n; (n = in.read(buf)) > 0; ) out.write(buf, 0, n);
    }

    static void copyTree(File from, File to) throws IOException {
        if (from.isDirectory()) {
            if (!to.isDirectory() && !to.mkdirs()) throw new IOException("cannot make " + to);
            File[] kids = from.listFiles();
            if (kids != null) for (File k : kids) copyTree(k, new File(to, k.getName()));
        } else {
            try (InputStream in = new FileInputStream(from); OutputStream out = new FileOutputStream(to)) {
                copy(in, out);
            }
        }
    }

    static boolean hasFiles(File dir) {
        File[] kids = dir.listFiles();
        if (kids == null) return false;
        for (File k : kids) if (k.isFile() || hasFiles(k)) return true;
        return false;
    }

    /** The current saves, copied aside; the folder's name, or null when there are none. */
    static String backup() throws IOException {
        File src = saveDir();
        if (!hasFiles(src)) return null;
        String name = "save_backup_" + stamp();
        copyTree(src, new File(Launcher.dataDir(), "user/" + name));
        return name;
    }

    static void write(Result r, String rel, InputStream in) throws IOException {
        File out = new File(saveDir(), rel);
        File dir = out.getParentFile();
        if (dir != null && !dir.isDirectory() && !dir.mkdirs()) throw new IOException("cannot make " + dir);
        try (OutputStream o = new FileOutputStream(out)) {
            copy(in, o);
        }
        r.files++;
    }

    /** Null when the ZIP holds no valid save files. */
    static Result importZip(ContentResolver cr, Uri uri) throws IOException {
        List<String> names = new ArrayList<>();
        long total = 0;
        try (ZipInputStream z = new ZipInputStream(cr.openInputStream(uri))) {
            for (ZipEntry e; (e = z.getNextEntry()) != null; ) {
                if (!e.isDirectory()) {
                    names.add(e.getName());
                    total += Math.max(0, e.getSize());
                }
            }
        }
        if (total > MAX_BYTES) return null;
        boolean stripSave = allUnderSave(names);
        int validCount = 0;
        for (String n : names) {
            if (sanitizeRel(n, stripSave) != null) validCount++;
        }
        if (validCount == 0) return null;

        Result r = new Result();
        r.backup = backup();
        try (ZipInputStream z = new ZipInputStream(cr.openInputStream(uri))) {
            for (ZipEntry e; (e = z.getNextEntry()) != null; ) {
                if (e.isDirectory()) continue;
                String rel = sanitizeRel(e.getName(), stripSave);
                if (rel != null) write(r, rel, z);
            }
        }
        return r.files > 0 ? r : null;
    }

    static void listTree(ContentResolver cr, Uri tree, String docId, String path, Map<String, Uri> out)
            throws IOException {
        Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, docId);
        String[] cols = {Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE};
        try (Cursor c = cr.query(children, cols, null, null, null)) {
            if (c == null) throw new IOException("cannot list the folder");
            while (c.moveToNext()) {
                String id = c.getString(0), name = c.getString(1), mime = c.getString(2);
                if (Document.MIME_TYPE_DIR.equals(mime)) listTree(cr, tree, id, path + name + "/", out);
                else out.put(path + name, DocumentsContract.buildDocumentUriUsingTree(tree, id));
                if (out.size() > 4096) throw new IOException("too many files: is this a save folder?");
            }
        }
    }

    /** Null when the folder holds no valid save files. */
    static Result importTree(ContentResolver cr, Uri tree) throws IOException {
        String root = DocumentsContract.getTreeDocumentId(tree);
        Map<String, Uri> files = new LinkedHashMap<>();
        listTree(cr, tree, root, "", files);
        boolean stripSave = allUnderSave(new ArrayList<>(files.keySet()));
        int validCount = 0;
        for (String n : files.keySet()) {
            if (sanitizeRel(n, stripSave) != null) validCount++;
        }
        if (validCount == 0) return null;

        Result r = new Result();
        r.backup = backup();
        for (Map.Entry<String, Uri> f : files.entrySet()) {
            String rel = sanitizeRel(f.getKey(), stripSave);
            if (rel == null) continue;
            try (InputStream in = cr.openInputStream(f.getValue())) {
                if (in != null) write(r, rel, in);
            }
        }
        return r.files > 0 ? r : null;
    }

    static void zipTree(ZipOutputStream z, File dir, String path) throws IOException {
        File[] kids = dir.listFiles();
        if (kids == null) return;
        for (File k : kids) {
            if (k.isDirectory()) {
                zipTree(z, k, path + k.getName() + "/");
            } else {
                z.putNextEntry(new ZipEntry(path + k.getName()));
                try (InputStream in = new FileInputStream(k)) {
                    copy(in, z);
                }
                z.closeEntry();
            }
        }
    }

    /** The ZIP written, or null when there are no saves to export. */
    static File export() throws IOException {
        if (!hasFiles(saveDir())) return null;
        File dir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
        if (!dir.isDirectory() && !dir.mkdirs()) throw new IOException("cannot make " + dir);
        File out = new File(dir, "OT2-saves-" + stamp() + ".zip");
        try (ZipOutputStream z = new ZipOutputStream(new FileOutputStream(out))) {
            zipTree(z, saveDir(), "save/");
        }
        return out;
    }
}
