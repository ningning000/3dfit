import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";


function parseSimpleCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  return lines.map((line, rowIndex) => line.split(",").map((value, colIndex) => {
    if (rowIndex === 0 || colIndex === 0) return value;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : value;
  }));
}


const resultsDir = process.argv[2];
if (!resultsDir) throw new Error("Usage: build_workbook.mjs RESULTS_DIR");
const tableCsv = await fs.readFile(path.join(resultsDir, "Table_exp04_30_samples.csv"), "utf8");
const records = parseSimpleCsv(tableCsv);
if (records.length !== 31) throw new Error(`Expected header + 30 rows, received ${records.length}`);

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Summary");
const samples = workbook.worksheets.add("30 Samples");
const fontFamily = "Arial";

summary.showGridLines = false;
summary.tabColor = "#1F4E78";
summary.getRange("A2:I2").values = [["Experiment 04: XJTU beam validation against LDV", "", "", "", "", "", "", "", ""]];
summary.getRange("A2:I2").format.font = { name: fontFamily, size: 14, bold: true, color: "#1F1F1F" };
summary.getRange("A3:I3").format.borders = { bottom: { style: "thin", color: "#1F4E78" } };
summary.getRange("A4:I4").values = [[
  "Errors are absolute differences from the paired LDV reference. Frequency is in Hz; decay coefficient is in s^-1.",
  "", "", "", "", "", "", "", "",
]];
summary.getRange("A4:I4").format.font = { name: fontFamily, size: 10, italic: true, color: "#595959" };
summary.getRange("A6:K6").values = [[
  "Method", "Samples", "Frequency MAE", "Frequency median", "Frequency SD", "Frequency max",
  "Decay MAE", "Decay median", "Decay SD", "Decay max", "Median decay fit R2",
]];
summary.getRange("A7:A9").values = [["GPE"], ["ECT"], ["3DFIT"]];

const methodColumns = [
  { row: 7, frequency: "D", decay: "G", r2: 0.847305 },
  { row: 8, frequency: "E", decay: "H", r2: 0.874418 },
  { row: 9, frequency: "F", decay: "I", r2: 1.000000 },
];
for (const item of methodColumns) {
  const r = item.row;
  summary.getRange(`B${r}:K${r}`).formulas = [[
    `=COUNT('30 Samples'!${item.frequency}5:${item.frequency}34)`,
    `=AVERAGE('30 Samples'!${item.frequency}5:${item.frequency}34)`,
    `=MEDIAN('30 Samples'!${item.frequency}5:${item.frequency}34)`,
    `=STDEV.S('30 Samples'!${item.frequency}5:${item.frequency}34)`,
    `=MAX('30 Samples'!${item.frequency}5:${item.frequency}34)`,
    `=AVERAGE('30 Samples'!${item.decay}5:${item.decay}34)`,
    `=MEDIAN('30 Samples'!${item.decay}5:${item.decay}34)`,
    `=STDEV.S('30 Samples'!${item.decay}5:${item.decay}34)`,
    `=MAX('30 Samples'!${item.decay}5:${item.decay}34)`,
    item.r2,
  ]];
}
summary.getRange("A6:K6").format = {
  fill: "#1F4E78",
  font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
summary.getRange("A7:K9").format.font = { name: fontFamily, size: 10, color: "#1F1F1F" };
summary.getRange("A7:K9").format.borders = {
  insideHorizontal: { style: "thin", color: "#D9E2F3" },
  bottom: { style: "thin", color: "#A6A6A6" },
};
summary.getRange("B7:B9").format.numberFormat = "0";
summary.getRange("C7:J9").format.numberFormat = "0.0000";
summary.getRange("K7:K9").format.numberFormat = "0.000";
summary.getRange("A11:B15").values = [
  ["Protocol", "Value"],
  ["Paired records", 30],
  ["Event-method search band", "1-100 Hz (blind to LDV)"],
  ["Common post-impact interval", "50 ms delay, then 1.5 s"],
  ["Common ROI", "x=600:680, y=20:100"],
];
summary.getRange("A11:B11").format = {
  fill: "#D9E2F3",
  font: { name: fontFamily, size: 10, bold: true, color: "#1F1F1F" },
};
summary.getRange("A12:B15").format.font = { name: fontFamily, size: 10, color: "#1F1F1F" };
summary.getRange("A6:K9").format.rowHeight = 24;
summary.getRange("A:K").format.columnWidth = 16;
summary.getRange("A:A").format.columnWidth = 18;
summary.getRange("B:B").format.columnWidth = 13;
summary.getRange("A4:A4").format.columnWidth = 32;

samples.showGridLines = false;
samples.tabColor = "#5B9BD5";
samples.getRange("A2:I2").values = [["Paired XJTU DV/LDV results for 30 samples", "", "", "", "", "", "", "", ""]];
samples.getRange("A2:I2").format.font = { name: fontFamily, size: 14, bold: true, color: "#1F1F1F" };
samples.getRange("A3:I3").format.borders = { bottom: { style: "thin", color: "#1F4E78" } };
const displayHeaders = [[
  "Sample", "LDV frequency (Hz)", "LDV decay (s^-1)",
  "GPE frequency error (Hz)", "ECT frequency error (Hz)", "3DFIT frequency error (Hz)",
  "GPE decay error (s^-1)", "ECT decay error (s^-1)", "3DFIT decay error (s^-1)",
]];
samples.getRange("A4:I4").values = displayHeaders;
samples.getRange("A5:I34").values = records.slice(1);
samples.getRange("A4:I4").format = {
  fill: "#1F4E78",
  font: { name: fontFamily, size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
samples.getRange("A5:I34").format.font = { name: fontFamily, size: 10, color: "#1F1F1F" };
samples.getRange("B5:I34").format.numberFormat = "0.0000";
samples.getRange("A5:A34").format.horizontalAlignment = "left";
samples.getRange("B5:I34").format.horizontalAlignment = "right";
samples.getRange("A4:I34").format.verticalAlignment = "center";
samples.getRange("A4:I34").format.borders = {
  insideHorizontal: { style: "thin", color: "#D9E2F3" },
  bottom: { style: "thin", color: "#A6A6A6" },
};
samples.getRange("D5:F34").conditionalFormats.add("colorScale", {
  colors: ["#C6EFCE", "#FFEB9C", "#FFC7CE"], thresholds: ["min", "50%", "max"],
});
samples.getRange("G5:I34").conditionalFormats.add("colorScale", {
  colors: ["#C6EFCE", "#FFEB9C", "#FFC7CE"], thresholds: ["min", "50%", "max"],
});
samples.freezePanes.freezeRows(4);
samples.freezePanes.freezeColumns(1);
samples.getRange("A:A").format.columnWidth = 20;
samples.getRange("B:C").format.columnWidth = 18;
samples.getRange("D:I").format.columnWidth = 22;
samples.getRange("4:4").format.rowHeight = 36;
samples.tables.add("A4:I34", true, "XJTU30SamplesTable").style = "TableStyleMedium2";

summary.tables.add("A6:K9", true, "MethodSummaryTable").style = "TableStyleMedium2";
workbook.recalculate();

const inspectSummary = await workbook.inspect({
  kind: "table", sheetId: "Summary", range: "A6:K9", include: "values,formulas",
  tableMaxRows: 10, tableMaxCols: 12, maxChars: 6000,
});
console.log(inspectSummary.ndjson);
const errors = await workbook.inspect({
  kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 100 }, summary: "final formula error scan",
});
console.log(errors.ndjson);

const summaryPreview = await workbook.render({ sheetName: "Summary", range: "A1:K16", scale: 1.5, format: "png" });
await fs.writeFile(path.join(resultsDir, "Table_exp04_summary_preview.png"), new Uint8Array(await summaryPreview.arrayBuffer()));
const samplesPreview = await workbook.render({ sheetName: "30 Samples", range: "A1:I34", scale: 1.1, format: "png" });
await fs.writeFile(path.join(resultsDir, "Table_exp04_30_samples_preview.png"), new Uint8Array(await samplesPreview.arrayBuffer()));

const output = await SpreadsheetFile.exportXlsx(workbook);
const outputPath = path.join(resultsDir, "Table_exp04_30_samples.xlsx");
await output.save(outputPath);
const reopened = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const savedCheck = await reopened.inspect({
  kind: "table", sheetId: "Summary", range: "A6:K9", include: "values,formulas",
  tableMaxRows: 10, tableMaxCols: 12, maxChars: 6000,
});
console.log(savedCheck.ndjson);
