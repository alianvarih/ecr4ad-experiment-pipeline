from pathlib import Path
import tempfile
import zipfile
from src.pipeline.artifacts import extract_essential_zip


def prepare(ctx):
    ctx.bmad = ctx.root / "data/bmad/camelyon16_256"
    EXPECTED = {
        "train/good": 5088,
        "valid/good/img": 117,
        "valid/Ungood/img": 119,
        "test/good/img": 1003,
        "test/Ungood/img": 994,
    }

    def valid_bmad(folder):
        return folder.is_dir() and all(
            len(list((folder / sub).glob("*.png"))) == expected for sub, expected in EXPECTED.items()
        )

    bmad_archives = ("Histopathology_AD.zip", "histopathology_ad.zip")

    def restore_bmad_archive(archive):
        with tempfile.TemporaryDirectory(dir=ctx.bmad.parent, prefix="bmad-data-") as staging:
            extract_essential_zip(archive, staging)
            prepared = next(
                (path for path in Path(staging).rglob(ctx.bmad.name) if valid_bmad(path)), None
            )
            if prepared is None:
                return None
            prepared.replace(ctx.bmad)
        return archive

    def restore_bmad_from(folder):
        mounted = [path for path in sorted(folder.rglob(ctx.bmad.name)) if valid_bmad(path)]
        if len(mounted) > 1:
            raise ValueError(f"Multiple complete BMAD folders found in {folder}: {mounted}")
        if mounted:
            ctx.bmad.symlink_to(mounted[0], target_is_directory=True)
            return mounted[0]
        for name in bmad_archives:
            for archive in sorted(folder.rglob(name)):
                if zipfile.is_zipfile(archive) and restore_bmad_archive(archive):
                    return archive
        return None

    if not valid_bmad(ctx.bmad):
        if ctx.bmad.is_symlink() and not ctx.bmad.exists():
            ctx.bmad.unlink()
        if ctx.bmad.exists():
            raise RuntimeError(
                f"Incomplete BMAD folder at {ctx.bmad}. Move it aside before restoring BMAD."
            )
        ctx.bmad.parent.mkdir(parents=True, exist_ok=True)
        archive = ctx.bmad.parent / "Histopathology_AD.zip"
        restored = restore_bmad_archive(archive) if zipfile.is_zipfile(archive) else None
        if restored is None:
            restored = ctx.artifacts.load_essential(
                "bmad_data", ("camelyon16_256/train/good/*.png", *bmad_archives), restore_bmad_from
            )
        if restored is None:
            import gdown

            print("Downloading BMAD from its official Google Drive file...", flush=True)
            with tempfile.TemporaryDirectory(dir=ctx.bmad.parent, prefix="bmad-upstream-") as staging:
                download = Path(staging) / archive.name
                result = gdown.download(
                    id="1pXbfOgESrGhqZHaf2LGriH6TEG17uDDN", output=str(download), quiet=False
                )
                if not result or not zipfile.is_zipfile(download) or not restore_bmad_archive(download):
                    raise RuntimeError(
                        "Could not restore BMAD. Check the YAML dataset, Internet access, "
                        "or attach a complete BMAD archive."
                    )
                download.replace(archive)
            restored = archive
        print("BMAD restored from:", restored)
    assert valid_bmad(ctx.bmad), "BMAD files are incomplete or have unexpected counts."
    print("BMAD ready:", sum(EXPECTED.values()), "PNG images")
