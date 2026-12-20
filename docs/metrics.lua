-- Render both views from the same HW3 snapshot, without a notebook kernel.
local file = assert(io.open(quarto.project.directory .. "/assets/metrics.json", "r"))
local models = pandoc.json.decode(file:read("*a")).models
file:close()

local rows = {
  {"baseline", "Логистическая регрессия"},
  {"logreg_balanced", "Регрессия с весами"},
  {"random_forest", "Случайный лес"}
}
local keys = {"average_precision", "roc_auc", "f1", "precision", "recall"}
local labels = {"Average Precision", "ROC AUC", "F1", "Precision", "Recall"}
local best = {}
for _, row in ipairs(rows) do
  for _, key in ipairs(keys) do
    local value = models[row[1]][key]
    assert(type(value) == "number" and value >= 0 and value <= 1, "Invalid metric: " .. key)
    best[key] = math.max(best[key] or 0, value)
  end
end

local function number(value)
  return (string.format("%.4f", value):gsub("%.", ","))
end

local function chart(title, first, second)
  local html = {'<section class="chart"><h2>' .. title .. '</h2>',
    '<div class="legend"><span>' .. labels[first] .. '</span><span>' .. labels[second] .. '</span></div>'}
  for _, row in ipairs(rows) do
    table.insert(html, '<div class="model-name">' .. row[2] .. '</div>')
    for _, i in ipairs({first, second}) do
      local v = models[row[1]][keys[i]]
      table.insert(html, string.format(
        '<div class="bar"><span class="visually-hidden">%s</span><div><i style="width:%.4f%%"></i></div>%s</div>',
        labels[i], v * 100, number(v)))
    end
  end
  table.insert(html, '</section>')
  return table.concat(html)
end

function Div(el)
  if el.identifier == "charts" then
    return pandoc.RawBlock("html", '<div class="charts">' ..
      chart("Качество ранжирования", 1, 2) .. chart("Точность и полнота", 4, 5) .. '</div>')
  elseif el.identifier == "metrics" then
    local html = {'<div class="metrics"><table class="table"><thead><tr><th>Модель</th>'}
    for _, label in ipairs(labels) do
      table.insert(html, "<th>" .. label .. "</th>")
    end
    table.insert(html, "</tr></thead><tbody>")
    for _, row in ipairs(rows) do
      table.insert(html, '<tr><th scope="row">' .. row[2] .. '</th>')
      for i, key in ipairs(keys) do
        local v = models[row[1]][key]
        local text = number(v)
        if v == best[key] then text = "<strong>" .. text .. "</strong>" end
        table.insert(html, string.format('<td data-label="%s">%s</td>', labels[i], text))
      end
      table.insert(html, "</tr>")
    end
    table.insert(html, "</tbody></table></div>")
    return pandoc.RawBlock("html", table.concat(html))
  end
end
