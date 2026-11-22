"""Convert report/report_zh.md to report/report_zh.docx with pandoc.

實作原理：
1. 由 pandoc 內建的 reference.docx 產生範本，修改為 A4 紙張、2.54 cm 邊界、
   中文字型「微軟正黑體」(Office 內建)、內文 11 pt、語言 zh-TW，並為表格加上框線；
2. 以 table_images.lua 依表格欄數縮放圖片、取消圖片表格的重複表頭、讓資料表格自動調整欄寬；
   並關閉 implicit_figures，避免圖片替代文字被重複當成圖說；
3. 呼叫 pandoc 輸出 report/report_zh.docx (圖片路徑相對於 report/)。

Usage:
    python3 report/word/build_docx.py
"""
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
SOURCE = os.path.join(REPORT, "report_zh.md")
OUTPUT = os.path.join(REPORT, "report_zh.docx")
REFERENCE = os.path.join(HERE, "reference.docx")
FILTER = os.path.join(HERE, "table_images.lua")

EAST_ASIA_FONT = "Microsoft JhengHei"
A4_SECTION = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
              '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
              'w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
TABLE_BORDERS = ('<w:tblBorders>' + ''.join(
    f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
    for side in ("top", "left", "bottom", "right", "insideH", "insideV")) + '</w:tblBorders>')


def build_reference():
    default = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                             check=True, capture_output=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "default.docx")
        with open(src, "wb") as handle:
            handle.write(default)
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(REFERENCE, "w",
                                                          zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "word/styles.xml":
                    xml = data.decode("utf-8")
                    # 預設字型：西文沿用主題字型，中文改為微軟正黑體；內文 11 pt；語言 zh-TW
                    xml = xml.replace('w:eastAsiaTheme="minorEastAsia"',
                                      f'w:eastAsia="{EAST_ASIA_FONT}"', 1)
                    xml = xml.replace('w:eastAsiaTheme="majorEastAsia"',
                                      f'w:eastAsia="{EAST_ASIA_FONT}"')
                    xml = re.sub(r'(<w:rPrDefault>.*?)<w:sz w:val="24" />\s*<w:szCs w:val="24" />',
                                 r'\1<w:sz w:val="22" /><w:szCs w:val="22" />', xml, 1, re.S)
                    xml = xml.replace('w:eastAsia="zh-CN"', 'w:eastAsia="zh-TW"', 1)
                    # 表格加框線
                    xml = xml.replace('<w:tblInd w:w="0" w:type="dxa" />',
                                      '<w:tblInd w:w="0" w:type="dxa" />' + TABLE_BORDERS, 1)
                    # 程式碼字型 (Verbatim Char，程式碼區塊也沿用) 縮小為 9 pt，減少長行換行
                    xml = re.sub(r'(w:styleId="VerbatimChar">.*?)<w:sz w:val="22" />',
                                 r'\1<w:sz w:val="18" />', xml, 1, re.S)
                    data = xml.encode("utf-8")
                elif item.filename == "word/document.xml":
                    xml = data.decode("utf-8")
                    # 以 A4 頁面設定取代範本原本的 section 設定 (pandoc 會沿用最後一個 sectPr)
                    xml = re.sub(r"<w:sectPr>.*?</w:sectPr>", "", xml, flags=re.S)
                    xml = xml.replace("</w:body>", A4_SECTION + "</w:body>")
                    data = xml.encode("utf-8")
                zout.writestr(item, data)


def main():
    if shutil.which("pandoc") is None:
        raise SystemExit("pandoc is not installed")
    build_reference()
    subprocess.run(["pandoc", SOURCE, "-f", "markdown-implicit_figures", "-t", "docx",
                    "--resource-path", REPORT, "--reference-doc", REFERENCE,
                    "--lua-filter", FILTER, "-o", OUTPUT], check=True)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
