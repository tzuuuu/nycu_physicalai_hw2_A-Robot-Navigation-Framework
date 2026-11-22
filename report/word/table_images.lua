-- 實作原理：調整 Markdown 表格在 Word 中的排版，Markdown 原稿不需加入任何 pandoc 專用語法。
-- 1. 以表格排列的圖片 (圖 1、圖 4)：依欄數平均分配 A4 版心寬度 (約 16 cm) 設定圖寬，
--    並把表頭列移到內文，避免 Word 在換頁時重複表頭 (圖片表格沒有真正的表頭)。
-- 2. 一般資料表格：清除 pipe table 依分隔線長度推算的固定欄寬，改由 Word 依內容自動調整，
--    避免數字與短欄位被擠成多行。
-- 3. 不在表格內的圖片：寬度設為版心寬度。
local TEXT_WIDTH_CM = 16.0

local function set_width(img, cm)
  img.attributes.width = string.format("%.1fcm", cm)
  img.attributes.height = nil
  return img
end

local function has_image(tbl)
  local found = false
  pandoc.walk_block(tbl, { Image = function() found = true end })
  return found
end

function Table(tbl)
  for i, spec in ipairs(tbl.colspecs) do
    tbl.colspecs[i] = { spec[1], pandoc.ColWidthDefault }
  end
  if not has_image(tbl) then
    return tbl
  end
  local cm = TEXT_WIDTH_CM / #tbl.colspecs - 0.4
  local body = tbl.bodies[1]
  local rows = {}
  for _, row in ipairs(tbl.head.rows) do table.insert(rows, row) end
  for _, row in ipairs(body.body) do table.insert(rows, row) end
  body.body = rows
  tbl.head.rows = {}
  return pandoc.walk_block(tbl, {
    Image = function(img) return set_width(img, cm) end
  })
end

function Para(para)
  if #para.content == 1 and para.content[1].t == "Image" then
    para.content[1] = set_width(para.content[1], TEXT_WIDTH_CM)
    return para
  end
end
