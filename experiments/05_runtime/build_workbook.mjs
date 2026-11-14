import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const experimentDir = new URL("../", import.meta.url);
const resultsDir = new URL("../../results/05_runtime/", import.meta.url);
const summary = JSON.parse(await fs.readFile(new URL("dataset_runtime_summary.json", resultsDir), "utf8"));
const detail = JSON.parse(await fs.readFile(new URL("per_record_runtime.json", resultsDir), "utf8"));

const workbook = Workbook.create();
const summarySheet = workbook.worksheets.add("Summary");
const detailSheet = workbook.worksheets.add("Per-record");

const navy = "#17365D";
const blue = "#D9EAF7";
const pale = "#F4F7FA";
const border = "#C8D2DC";

summarySheet.showGridLines = false;
summarySheet.tabColor = navy;
summarySheet.getRange("A2:H2").merge();
summarySheet.getRange("A2").values = [["Runtime on the real datasets"]];
summarySheet.getRange("A2:H2").format = {
  fill: navy,
  font: { bold: true, color: "#FFFFFF", size: 15 },
  verticalAlignment: "center",
};
summarySheet.getRange("A2:H2").format.rowHeight = 28;
summarySheet.getRange("A3:H3").merge();
summarySheet.getRange("A3").values = [[
  "One logical core of an Intel Core i9-11900KF. Method-only timing after one warm-up call. 3DFIT uses at most 200,000 raw events per polarity."
]];
summarySheet.getRange("A3:H3").format = {
  fill: pale,
  font: { color: "#44546A", italic: true, size: 9 },
  wrapText: true,
  verticalAlignment: "center",
};
summarySheet.getRange("A3:H3").format.rowHeight = 31;

const summaryHeaders = [
  "Method", "Experiment data", "Records", "Average ROI events", "Duration (s)",
  "Window (ms)", "Mean runtime (s)", "Std. runtime (s)"
];
summarySheet.getRange("A5:H5").values = [summaryHeaders];
summarySheet.getRange("A5:H5").format = {
  fill: blue,
  font: { bold: true, color: navy },
  borders: { preset: "all", style: "thin", color: border },
  wrapText: true,
  verticalAlignment: "center",
};
summarySheet.getRange("A5:H5").format.rowHeight = 30;
const summaryValues = summary.map((row) => [
  row.method,
  row.dataset,
  row.records,
  row.average_event_count,
  row.duration_s,
  row.window_ms === "" ? "--" : Number(row.window_ms),
  row.mean_runtime_s,
  row.std_runtime_s,
]);
summarySheet.getRange(`A6:H${5 + summaryValues.length}`).values = summaryValues;
summarySheet.getRange(`A6:H${5 + summaryValues.length}`).format = {
  borders: { preset: "all", style: "thin", color: border },
  verticalAlignment: "center",
};
summarySheet.getRange("C6:C11").setNumberFormat("0");
summarySheet.getRange("D6:D11").setNumberFormat("#,##0");
summarySheet.getRange("E6:F11").setNumberFormat("0.0");
summarySheet.getRange("G6:H11").setNumberFormat("0.000");
summarySheet.getRange("A6:B11").format.font = { bold: true, color: "#243447" };
summarySheet.freezePanes.freezeRows(5);
summarySheet.getRange("A:H").format.verticalAlignment = "center";
summarySheet.getRange("A:A").format.columnWidth = 12;
summarySheet.getRange("B:B").format.columnWidth = 18;
summarySheet.getRange("C:C").format.columnWidth = 11;
summarySheet.getRange("D:D").format.columnWidth = 17;
summarySheet.getRange("E:F").format.columnWidth = 14;
summarySheet.getRange("G:H").format.columnWidth = 18;

detailSheet.showGridLines = false;
detailSheet.tabColor = "#5B9BD5";
detailSheet.getRange("A2:K2").merge();
detailSheet.getRange("A2").values = [["Per-record runtime measurements"]];
detailSheet.getRange("A2:K2").format = {
  fill: navy,
  font: { bold: true, color: "#FFFFFF", size: 14 },
  verticalAlignment: "center",
};
detailSheet.getRange("A2:K2").format.rowHeight = 27;
const detailHeaders = [
  "Dataset", "Sample ID", "Method", "ROI events", "Duration (s)", "Window (ms)",
  "Runtime (s)", "Success", "Target frequency (Hz)", "Estimated frequency (Hz)", "Data file"
];
detailSheet.getRange("A4:K4").values = [detailHeaders];
detailSheet.getRange("A4:K4").format = {
  fill: blue,
  font: { bold: true, color: navy },
  borders: { preset: "all", style: "thin", color: border },
  wrapText: true,
  verticalAlignment: "center",
};
detailSheet.getRange("A4:K4").format.rowHeight = 32;
const detailValues = detail.map((row) => [
  row.dataset,
  row.sample_id,
  row.method,
  row.event_count,
  row.duration_s,
  row.window_ms === "" ? "--" : Number(row.window_ms),
  row.runtime_s,
  row.success,
  row.target_frequency_hz === "" ? "" : Number(row.target_frequency_hz),
  row.estimated_frequency_hz === "" ? "" : Number(row.estimated_frequency_hz),
  row.data_file,
]);
const detailLastRow = 4 + detailValues.length;
detailSheet.getRange(`A5:K${detailLastRow}`).values = detailValues;
detailSheet.getRange(`A5:K${detailLastRow}`).format = {
  borders: { preset: "all", style: "thin", color: "#E1E6EA" },
  verticalAlignment: "center",
};
detailSheet.getRange(`D5:D${detailLastRow}`).setNumberFormat("#,##0");
detailSheet.getRange(`E5:F${detailLastRow}`).setNumberFormat("0.0");
detailSheet.getRange(`G5:G${detailLastRow}`).setNumberFormat("0.000");
detailSheet.getRange(`I5:J${detailLastRow}`).setNumberFormat("0.000");
detailSheet.freezePanes.freezeRows(4);
detailSheet.getRange("A:A").format.columnWidth = 16;
detailSheet.getRange("B:B").format.columnWidth = 23;
detailSheet.getRange("C:C").format.columnWidth = 10;
detailSheet.getRange("D:D").format.columnWidth = 13;
detailSheet.getRange("E:F").format.columnWidth = 14;
detailSheet.getRange("G:G").format.columnWidth = 14;
detailSheet.getRange("H:H").format.columnWidth = 11;
detailSheet.getRange("I:J").format.columnWidth = 21;
detailSheet.getRange("K:K").format.columnWidth = 39;

workbook.recalculate();

const inspection = await workbook.inspect({
  kind: "region",
  sheetId: "Summary",
  range: "A2:H11",
  maxChars: 6000,
});
console.log(inspection.ndjson);
const errorInspection = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  maxChars: 3000,
});
console.log(errorInspection.ndjson);

const summaryPreview = await workbook.render({
  sheetName: "Summary",
  range: "A2:H11",
  scale: 1.4,
  format: "png",
});
await fs.writeFile(new URL("summary_preview.png", resultsDir), new Uint8Array(await summaryPreview.arrayBuffer()));
const detailPreview = await workbook.render({
  sheetName: "Per-record",
  range: "A2:K18",
  scale: 1.0,
  format: "png",
});
await fs.writeFile(new URL("per_record_preview.png", resultsDir), new Uint8Array(await detailPreview.arrayBuffer()));

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(new URL("runtime_results.xlsx", resultsDir).pathname);
console.log(`Saved ${new URL("runtime_results.xlsx", resultsDir).pathname}`);
