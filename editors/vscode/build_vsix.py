"""Package editors/vscode into a standards-compliant OPC .vsix extension archive."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".json" ContentType="application/json"/>
  <Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".md" ContentType="text/markdown"/>
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
</Types>
"""


def build_vsix(ext_dir: Path, out_vsix: Path) -> Path:
    pkg = json.loads((ext_dir / "package.json").read_text(encoding="utf-8"))
    manifest_xml = f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">
  <Metadata>
    <Identity Language="en-US" Id="{pkg['name']}" Version="{pkg['version']}" Publisher="{pkg['publisher']}"/>
    <DisplayName>{pkg['displayName']}</DisplayName>
    <Description xml:space="preserve">{pkg['description']}</Description>
    <Categories>{",".join(pkg.get('categories', []))}</Categories>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>
  </Assets>
</PackageManifest>
"""
    out_vsix.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_vsix, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES_XML)
        zf.writestr("extension.vsixmanifest", manifest_xml)
        for rel in ("package.json", "language-configuration.json", "extension.js", "syntaxes/formalang.tmLanguage.json"):
            fp = ext_dir / rel
            zf.write(fp, arcname=f"extension/{rel}")
    return out_vsix


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    out = here / "formalang-vscode-1.3.0.vsix"
    build_vsix(here, out)
    print(f"Built {out} ({out.stat().st_size:,} bytes)")
