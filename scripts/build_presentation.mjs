import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { Presentation, PresentationFile } from "@oai/artifact-tool";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(SCRIPT_DIR, "..");
const BUILD_DIR = path.join(ROOT, ".codex-build", "presentation");
const RENDER_DIR = path.join(BUILD_DIR, "rendered");
const OUTPUT_DIR = path.join(ROOT, "output", "pptx");
const CANDIDATE = path.join(BUILD_DIR, "candidate.pptx");
const FINAL = path.join(OUTPUT_DIR, "NYC_Arrest_Hotspot_Model_Comparison.pptx");
const RECEIPT = path.join(BUILD_DIR, "NYC_Arrest_Hotspot_Model_Comparison.validation.json");
const SKILL_DIR = "/Users/sunnyyueh/.codex/plugins/cache/openai-primary-runtime/presentations/26.1119.11507/skills/presentations";
const PYTHON = "/Users/sunnyyueh/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3";

const COLOR = {
  navy: "#16324F",
  blue: "#2E86AB",
  orange: "#F18F01",
  red: "#C73E1D",
  paleBlue: "#EAF3F7",
  lightBlue: "#CFE6F1",
  ink: "#20262C",
  gray: "#66717E",
  lightGray: "#EEF1F3",
  white: "#FFFFFF",
};

const ASSET = (name) => path.join(ROOT, "artifacts", "figures", name);

const notes = {
  1: "This project asks whether census-tract characteristics can help predict where arrests are spatially concentrated in New York City. I focus on comparing models and understanding why their results differ. I will keep the data description brief and spend most of the presentation on validation, tuning, predictive performance, coefficient behavior, and model limitations.",
  2: "The outcome is not the arrest count by itself. I use Local Getis-Ord Gi* to measure whether a tract is part of a local concentration of high counts. The statistic uses each tract and its Queen-contiguity neighbors, so it incorporates nearby patterns. This map shows positive concentrations in red and negative values in blue. The model tries to predict the continuous Gi* z-score. A secondary classifier later uses Gi* greater than 1.96, but the regression comparison remains the main analysis. Source: NYC Open Data arrest records and 2020 Census Tracts; author calculation.",
  3: "The unit of analysis is one census tract. I assigned almost all valid 2025 arrest points to tract polygons, then joined the tracts to ACS estimates by GEOID. The supervised sample contains 2,243 populated tracts and 13 ACS predictors. The predictors describe population, income, employment, education, housing, commuting, vehicle access, rent, and inequality. This is the only data-focused slide. The main limitation to remember is that residential ACS characteristics do not measure land use, visitors, daily population flows, or policing decisions.",
  4: "I grouped folds by Neighborhood Tabulation Area so that tracts from the same NTA stay together. This creates a harder and more credible test than randomly dividing nearby tracts. Within each outer training set, I ran another grouped search for the regularized models and PCR. Imputation, standardization, Forward-BIC selection, and PCA all occur inside the training data. The untouched outer fold supplies the evaluation prediction. After evaluation, I fit models on all tracts only to describe coefficients and selected variables, not to report test performance.",
  5: "Each model answers a different question. The mean baseline shows whether the ACS features add predictive value at all. Full OLS gives a familiar coefficient reference. Forward-BIC and Lasso produce sparse models through different mechanisms. Ridge keeps all predictors but reduces unstable coefficient magnitudes. Elastic Net combines sparsity with stabilization when predictors overlap. PCR removes collinearity by rotating the feature space, although its components maximize variation in the predictors rather than variation related to Gi*. Comparing these models matters more than choosing one algorithm in isolation.",
  6: "Alpha controls the amount of shrinkage for Ridge and Lasso. Elastic Net adds rho, which determines the balance between L1 and L2 penalties. PCR tunes the number of retained components. I selected these settings separately inside every outer training fold. The full-data values shown here are descriptive and help explain the final fitted models. They are not reused as test results. This distinction matters because tuning once on the full dataset would allow information from the evaluation folds to influence the model choice.",
  7: "Forward-BIC OLS has the lowest pooled out-of-fold RMSE, but Elastic Net is almost identical. Both improve on the mean baseline by about nine percent. The other feature-based models also beat the baseline, although their differences are small. The best R-squared is about 0.17, so the models capture some tract-level signal but leave most Gi* variation unexplained. I treat Forward-BIC and Elastic Net as practically tied. Reporting one as a clear winner would place too much meaning on the third decimal place. Source: author calculations from nested NTA-grouped cross-validation.",
  8: "Each blue point represents one outer-fold RMSE, while the orange diamond shows pooled out-of-fold RMSE. Fold 1 is difficult for every model and Fold 3 is generally easier. The spread within a model is much larger than the 0.00017 gap between Forward-BIC and Elastic Net. PCR performs best in one fold, and the leading model changes slightly in other folds. This supports the practical-tie conclusion and shows why grouped validation provides more information than a single average score. Source: author calculations.",
  9: "No vehicle available is the most stable Forward-BIC predictor because it appears in all five outer training samples. Poverty, unemployment, and log population alternate across folds, which is reasonable because several socioeconomic measures overlap. The standardized no-vehicle coefficient stays positive across OLS, Ridge, Lasso, and Elastic Net. Ridge reduces coefficient magnitudes without removing variables. Lasso and Elastic Net can produce exact zeros. Forward-BIC makes a discrete selection. Stability across these methods supports predictive usefulness, but it does not establish a behavioral or causal effect. Source: author calculations.",
  10: "The scatter plot shows strong regression toward the mean. Predictions remain near the center even when observed Gi* values exceed two or three. This explains why the overall RMSE can look reasonable while the model misses the rare tracts most relevant to hotspot analysis. The map places those out-of-fold errors in space. Positive residuals appear in red because observed concentration is higher than predicted. Blue tracts are overpredictions. Spatial clustering may remain in the errors, but I did not run a formal Moran's I test on the residuals. Source: author calculations.",
  11: "I treat classification as a secondary exploratory task because only 14 tracts meet the Gi* greater than 1.96 definition. Balanced class weights help the model pay attention to the rare positive class. ROC-AUC is 0.821, but PR-AUC is only 0.046. At a 0.5 threshold, recall reaches 0.714, meaning the model identifies 10 of the 14 hotspots. Precision is only 0.018 because 533 non-hotspots also receive positive labels. Ranking has some value, but the default classification rule is not precise enough for practical use.",
  12: "The main conclusion is not that one algorithm dominates. Forward-BIC reaches the lowest RMSE with two predictors, while Elastic Net reaches nearly the same performance through shrinkage and sparsity. The limited R-squared and the residual plots show that residential ACS variables cannot explain many high-concentration locations. A stronger next version would add land use, transit, institutional locations, and daytime population, then test residual spatial autocorrelation. Finally, arrest data reflect both events and enforcement decisions, so this analysis is best understood as a model-comparison exercise rather than a public-safety scoring system.",
};

function addText(slide, text, position, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position,
    fill: "none",
    line: { fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = {
    typeface: "Arial",
    fontSize: "20pt",
    color: COLOR.ink,
    autoFit: "shrinkText",
    ...style,
  };
  return shape;
}

function addTitle(slide, text, number) {
  slide.background.fill = COLOR.white;
  addText(slide, text, { left: 64, top: 34, width: 1115, height: 58 }, {
    fontSize: "32pt",
    bold: true,
    color: COLOR.navy,
  });
  slide.shapes.add({
    geometry: "rect",
    position: { left: 64, top: 98, width: 112, height: 5 },
    fill: COLOR.orange,
    line: { fill: COLOR.orange, width: 0 },
  });
  addText(slide, String(number), { left: 1180, top: 646, width: 36, height: 28 }, {
    fontSize: "11pt",
    color: COLOR.gray,
    alignment: "right",
  });
}

function addSectionLabel(slide, text, position) {
  return addText(slide, text.toUpperCase(), position, {
    fontSize: "12pt",
    bold: true,
    color: COLOR.blue,
    letterSpacing: 1.2,
  });
}

function addStat(slide, value, label, position, color = COLOR.navy) {
  addText(slide, value, { left: position.left, top: position.top, width: position.width, height: 58 }, {
    fontSize: "31pt",
    bold: true,
    color,
    alignment: "center",
  });
  addText(slide, label, { left: position.left + 8, top: position.top + 62, width: position.width - 16, height: 72 }, {
    fontSize: "16pt",
    color: COLOR.ink,
    alignment: "center",
  });
}

async function addImage(slide, filePath, position, alt) {
  const imageBytes = await fs.readFile(filePath);
  const image = slide.images.add({ blob: imageBytes, contentType: "image/png", fit: "contain", position });
  image.alt = alt;
  return image;
}

function styleTable(table, headerColumns, bodyFont = "15pt") {
  table.styleOptions = { headerRow: true, bandedRows: true };
  table.borders.assign({ style: "solid", fill: "#CAD1D7", width: 1 });
  for (let column = 0; column < headerColumns; column += 1) {
    const cell = table.getCell(0, column);
    cell.fill = COLOR.navy;
    cell.text.style = {
      typeface: "Arial",
      fontSize: "15pt",
      bold: true,
      color: COLOR.white,
      alignment: "center",
      autoFit: "shrinkText",
    };
  }
  for (let row = 1; row < table.rows.length; row += 1) {
    for (let column = 0; column < headerColumns; column += 1) {
      const cell = table.getCell(row, column);
      cell.text.style = {
        typeface: "Arial",
        fontSize: bodyFont,
        color: COLOR.ink,
        alignment: column === 0 ? "left" : "center",
        autoFit: "shrinkText",
      };
      if (row % 2 === 0) cell.fill = COLOR.paleBlue;
    }
  }
}

function setNotes(slide, index) {
  slide.speakerNotes.text = notes[index];
  slide.speakerNotes.setVisible(true);
}

async function writeBlob(target, blob) {
  await fs.writeFile(target, new Uint8Array(await blob.arrayBuffer()));
}

async function build() {
  await fs.mkdir(RENDER_DIR, { recursive: true });
  await fs.mkdir(OUTPUT_DIR, { recursive: true });

  const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });

  // Slide 1
  {
    const slide = presentation.slides.add();
    slide.background.fill = COLOR.navy;
    addText(slide, "Explaining and Predicting Spatial\nConcentrations of Arrests in New York City", { left: 78, top: 132, width: 1100, height: 210 }, {
      fontSize: "42pt",
      bold: true,
      color: COLOR.white,
    });
    addText(slide, "A comparison of linear, regularized, dimension-reduction, and classification models", { left: 82, top: 366, width: 1060, height: 74 }, {
      fontSize: "22pt",
      color: COLOR.lightBlue,
    });
    slide.shapes.add({ geometry: "rect", position: { left: 82, top: 468, width: 190, height: 7 }, fill: COLOR.orange, line: { fill: COLOR.orange, width: 0 } });
    addText(slide, "Sunny Yueh\nCS655 Final Project\nNovember 2026", { left: 82, top: 510, width: 760, height: 100 }, {
      fontSize: "17pt",
      color: COLOR.white,
    });
    addText(slide, "MODEL COMPARISON", { left: 982, top: 626, width: 220, height: 32 }, {
      fontSize: "11pt",
      bold: true,
      color: "#8DBBD0",
      alignment: "right",
    });
    setNotes(slide, 1);
  }

  // Slide 2
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Research Question and Target", 2);
    addSectionLabel(slide, "Research question", { left: 66, top: 126, width: 300, height: 28 });
    addText(slide, "How well can ACS socioeconomic and housing characteristics predict the spatial concentration of 2025 arrests across New York City census tracts?", { left: 66, top: 158, width: 470, height: 190 }, {
      fontSize: "23pt",
      bold: true,
      color: COLOR.navy,
    });
    addSectionLabel(slide, "Primary target", { left: 66, top: 380, width: 300, height: 28 });
    addText(slide, "Local Getis-Ord Gi* z-score", { left: 66, top: 414, width: 460, height: 42 }, {
      fontSize: "21pt",
      bold: true,
      color: COLOR.blue,
    });
    addText(slide, "A large positive value means that a tract belongs to a local concentration of high arrest counts. Gi* is the outcome to predict, not an explanation of why the concentration exists.", { left: 66, top: 466, width: 470, height: 138 }, {
      fontSize: "17pt",
      color: COLOR.ink,
    });
    await addImage(slide, ASSET("gi_zscore_map.png"), { left: 560, top: 120, width: 650, height: 520 }, "Map of Local Getis-Ord Gi* z-scores across New York City census tracts");
    addText(slide, "Source: NYC Open Data and 2020 Census Tracts. Author calculation.", { left: 624, top: 638, width: 520, height: 24 }, {
      fontSize: "9pt",
      color: COLOR.gray,
      alignment: "center",
    });
    setNotes(slide, 2);
  }

  // Slide 3
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Data and Modeling Variables", 3);
    addText(slide, "2025 NYPD arrest locations + 2020 census tracts + 2020-2024 ACS five-year estimates", { left: 80, top: 134, width: 1120, height: 54 }, {
      fontSize: "21pt",
      bold: true,
      color: COLOR.navy,
      alignment: "center",
    });
    addStat(slide, "278,953", "Valid 2025 arrest records", { left: 72, top: 242, width: 270 });
    addStat(slide, "2,325", "Tracts with exact ACS matches", { left: 356, top: 242, width: 270 }, COLOR.blue);
    addStat(slide, "2,243", "Populated tracts used for modeling", { left: 640, top: 242, width: 270 });
    addStat(slide, "13 + 14", "ACS predictors + Gi* hotspots", { left: 924, top: 242, width: 270 }, COLOR.orange);
    slide.shapes.add({ geometry: "roundRect", position: { left: 128, top: 470, width: 1024, height: 105 }, fill: COLOR.paleBlue, line: { style: "solid", fill: "#BCD4E0", width: 1 } });
    addText(slide, "Arrest records describe recorded enforcement events. They do not measure all crime or the behavior of tract residents.", { left: 176, top: 498, width: 930, height: 58 }, {
      fontSize: "18pt",
      bold: true,
      color: COLOR.navy,
      alignment: "center",
    });
    setNotes(slide, 3);
  }

  // Slide 4
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Nested Grouped Validation", 4);
    addText(slide, "Neighborhood Tabulation Areas stay intact across every split", { left: 80, top: 126, width: 1120, height: 42 }, {
      fontSize: "20pt",
      color: COLOR.gray,
      alignment: "center",
    });
    const boxes = [
      { left: 70, title: "Outer evaluation", body: "5 NTA-grouped folds\nUntouched test fold", fill: "#DDEEF5" },
      { left: 372, title: "Inner tuning", body: "3 grouped folds\nRidge, Lasso, Elastic Net, PCR", fill: "#EAF3F7" },
      { left: 674, title: "Training pipeline", body: "Imputation and standardization\nSelection or PCA\nModel fitting", fill: "#F6E8CE" },
      { left: 976, title: "Evaluation output", body: "Pooled out-of-fold\nRMSE, MAE, R-squared", fill: "#F3DDD7" },
    ];
    for (const item of boxes) {
      slide.shapes.add({ geometry: "roundRect", position: { left: item.left, top: 250, width: 230, height: 220 }, fill: item.fill, line: { style: "solid", fill: COLOR.navy, width: 1 } });
      addText(slide, item.title, { left: item.left + 18, top: 278, width: 194, height: 44 }, { fontSize: "19pt", bold: true, color: COLOR.navy, alignment: "center" });
      addText(slide, item.body, { left: item.left + 18, top: 340, width: 194, height: 100 }, { fontSize: "15pt", color: COLOR.ink, alignment: "center" });
    }
    for (const left of [310, 612, 914]) {
      slide.shapes.add({ geometry: "rightArrow", position: { left, top: 330, width: 50, height: 44 }, fill: COLOR.orange, line: { fill: COLOR.orange, width: 0 } });
    }
    addText(slide, "Full-data fits come after evaluation and are used only for descriptive coefficients and selected features.", { left: 172, top: 536, width: 936, height: 68 }, {
      fontSize: "18pt",
      color: COLOR.navy,
      bold: true,
      alignment: "center",
    });
    setNotes(slide, 4);
  }

  // Slide 5
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Models Compared", 5);
    addSectionLabel(slide, "Reference and selection", { left: 72, top: 130, width: 480, height: 30 });
    addSectionLabel(slide, "Shrinkage and dimension reduction", { left: 672, top: 130, width: 500, height: 30 });
    const leftModels = [
      ["Mean Baseline", "Tests whether the predictors improve on a constant prediction."],
      ["Full OLS", "Provides an interpretable coefficient benchmark."],
      ["Forward-BIC OLS", "Adds variables only when they reduce BIC, which penalizes model size."],
    ];
    const rightModels = [
      ["Ridge", "Applies L2 shrinkage while retaining all predictors."],
      ["Lasso", "Uses an L1 penalty that can set coefficients exactly to zero."],
      ["Elastic Net", "Combines L1 sparsity with L2 stabilization."],
      ["PCR", "Predicts from orthogonal principal components."],
    ];
    let top = 184;
    for (const [name, body] of leftModels) {
      addText(slide, name, { left: 74, top, width: 510, height: 38 }, { fontSize: "21pt", bold: true, color: COLOR.navy });
      addText(slide, body, { left: 74, top: top + 42, width: 510, height: 60 }, { fontSize: "16pt", color: COLOR.ink });
      slide.shapes.add({ geometry: "rect", position: { left: 74, top: top + 108, width: 500, height: 1 }, fill: "#D7DDE1", line: { fill: "#D7DDE1", width: 0 } });
      top += 138;
    }
    top = 184;
    for (const [name, body] of rightModels) {
      addText(slide, name, { left: 674, top, width: 510, height: 34 }, { fontSize: "20pt", bold: true, color: COLOR.blue });
      addText(slide, body, { left: 674, top: top + 36, width: 510, height: 52 }, { fontSize: "15pt", color: COLOR.ink });
      slide.shapes.add({ geometry: "rect", position: { left: 674, top: top + 92, width: 500, height: 1 }, fill: "#D7DDE1", line: { fill: "#D7DDE1", width: 0 } });
      top += 112;
    }
    setNotes(slide, 5);
  }

  // Slide 6
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Tuning and Model Complexity", 6);
    const values = [
      ["Model", "Values tested", "Complexity control", "Full-data descriptive fit"],
      ["Ridge", "alpha: 0.1, 1, 10, 100", "L2 penalty strength", "alpha = 100"],
      ["Lasso", "alpha: 0.001, 0.01, 0.05, 0.1", "L1 penalty strength", "alpha = 0.01"],
      ["Elastic Net", "alpha: 0.001, 0.01, 0.05, 0.1\nrho: 0.25, 0.50, 0.75", "Penalty strength and mix", "alpha = 0.05\nrho = 0.50"],
      ["PCR", "components: 4, 6, 8, 10, 12", "Retained dimensions", "12 components"],
    ];
    const table = slide.tables.add({ rows: 5, columns: 4, left: 72, top: 154, width: 1136, height: 398, columnWidths: [170, 370, 285, 311], values });
    styleTable(table, 4, "15pt");
    addText(slide, "Outer-fold settings may differ because every training sample contains different NTAs.", { left: 140, top: 586, width: 1000, height: 46 }, {
      fontSize: "18pt",
      bold: true,
      color: COLOR.navy,
      alignment: "center",
    });
    setNotes(slide, 6);
  }

  // Slide 7
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Overall Model Performance", 7);
    await addImage(slide, ASSET("regression_metrics.png"), { left: 58, top: 122, width: 720, height: 490 }, "Horizontal bar chart comparing out-of-fold RMSE for seven regression specifications");
    const values = [
      ["Model", "RMSE", "R²", "Fit size"],
      ["Forward-BIC OLS", "0.433", "0.169", "2 predictors"],
      ["Elastic Net", "0.433", "0.168", "4 nonzero"],
      ["Mean Baseline", "0.476", "-0.007", "1 mean"],
    ];
    const table = slide.tables.add({ rows: 4, columns: 4, left: 792, top: 162, width: 420, height: 238, columnWidths: [154, 78, 72, 116], values });
    styleTable(table, 4, "13pt");
    slide.shapes.add({ geometry: "roundRect", position: { left: 804, top: 438, width: 396, height: 110 }, fill: COLOR.paleBlue, line: { style: "solid", fill: "#BCD4E0", width: 1 } });
    addText(slide, "0.00017", { left: 828, top: 452, width: 160, height: 46 }, { fontSize: "27pt", bold: true, color: COLOR.orange, alignment: "center" });
    addText(slide, "RMSE difference between\nthe two leading models", { left: 982, top: 458, width: 196, height: 64 }, { fontSize: "15pt", bold: true, color: COLOR.navy, alignment: "center" });
    addText(slide, "Every fitted feature model improves on the mean baseline, but only modestly.", { left: 806, top: 570, width: 390, height: 60 }, { fontSize: "16pt", color: COLOR.ink, alignment: "center" });
    setNotes(slide, 7);
  }

  // Slide 8
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Fold-to-Fold Stability", 8);
    addText(slide, "Fold variation is much larger than the gap between the two leading models", { left: 88, top: 118, width: 1096, height: 48 }, {
      fontSize: "22pt",
      bold: true,
      color: COLOR.navy,
      alignment: "center",
    });
    await addImage(slide, ASSET("regression_fold_rmse.png"), { left: 74, top: 176, width: 1132, height: 450 }, "Dot plot of five outer-fold RMSE values and pooled RMSE for each model");
    addText(slide, "Forward-BIC fold SD  0.052", { left: 188, top: 620, width: 360, height: 32 }, { fontSize: "14pt", bold: true, color: COLOR.blue, alignment: "center" });
    addText(slide, "Elastic Net fold SD  0.051", { left: 730, top: 620, width: 360, height: 32 }, { fontSize: "14pt", bold: true, color: COLOR.orange, alignment: "center" });
    setNotes(slide, 8);
  }

  // Slide 9
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Selection and Coefficient Shrinkage", 9);
    await addImage(slide, ASSET("forward_bic_selection_frequency.png"), { left: 60, top: 126, width: 650, height: 380 }, "Bar chart showing Forward-BIC predictor selection counts across five outer folds");
    addSectionLabel(slide, "What changes across models", { left: 742, top: 136, width: 420, height: 28 });
    addText(slide, "Forward-BIC makes a discrete selection. Ridge shrinks every coefficient. Lasso and Elastic Net can set coefficients to zero.", { left: 742, top: 174, width: 450, height: 120 }, {
      fontSize: "18pt",
      color: COLOR.ink,
    });
    slide.shapes.add({ geometry: "roundRect", position: { left: 754, top: 326, width: 416, height: 96 }, fill: "#F7E4DF", line: { style: "solid", fill: "#E2B2A7", width: 1 } });
    addText(slide, "Predictive association,\nnot a causal effect", { left: 790, top: 348, width: 344, height: 58 }, { fontSize: "20pt", bold: true, color: COLOR.red, alignment: "center" });
    const values = [
      ["Predictor", "OLS", "BIC", "Ridge", "Lasso", "Elastic"],
      ["No vehicle available", "0.165", "0.179", "0.143", "0.160", "0.146"],
    ];
    const table = slide.tables.add({ rows: 2, columns: 6, left: 94, top: 530, width: 1092, height: 104, columnWidths: [272, 164, 164, 164, 164, 164], values });
    styleTable(table, 6, "14pt");
    setNotes(slide, 9);
  }

  // Slide 10
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Prediction Errors and Spatial Residuals", 10);
    addText(slide, "Forward-BIC OLS follows the center of the Gi* distribution but underpredicts extreme positive values", { left: 86, top: 112, width: 1108, height: 48 }, {
      fontSize: "20pt",
      bold: true,
      color: COLOR.navy,
      alignment: "center",
    });
    await addImage(slide, ASSET("best_model_scatter.png"), { left: 76, top: 170, width: 532, height: 438 }, "Scatter plot of observed and out-of-fold predicted Gi* z-scores");
    await addImage(slide, ASSET("best_model_residual_map.png"), { left: 660, top: 170, width: 532, height: 438 }, "Map of observed minus predicted Gi* residuals for Forward-BIC OLS");
    addText(slide, "Residual = observed Gi* - predicted Gi*", { left: 116, top: 608, width: 470, height: 28 }, { fontSize: "13pt", color: COLOR.gray, alignment: "center" });
    addText(slide, "Red = underprediction    Blue = overprediction", { left: 690, top: 608, width: 480, height: 28 }, { fontSize: "13pt", bold: true, color: COLOR.ink, alignment: "center" });
    addText(slide, "Descriptive map. Residual spatial autocorrelation was not formally tested.", { left: 318, top: 646, width: 650, height: 24 }, { fontSize: "10pt", color: COLOR.gray, alignment: "center" });
    setNotes(slide, 10);
  }

  // Slide 11
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Secondary Hotspot Classifier", 11);
    addText(slide, "14 positive tracts out of 2,243", { left: 78, top: 132, width: 1124, height: 50 }, {
      fontSize: "25pt",
      bold: true,
      color: COLOR.orange,
      alignment: "center",
    });
    const values = [
      ["Model", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"],
      ["Balanced Logistic Regression", "0.821", "0.046", "0.018", "0.714", "0.036"],
    ];
    const table = slide.tables.add({ rows: 2, columns: 6, left: 84, top: 224, width: 1112, height: 142, columnWidths: [302, 162, 162, 162, 162, 162], values });
    styleTable(table, 6, "16pt");
    slide.shapes.add({ geometry: "roundRect", position: { left: 126, top: 424, width: 470, height: 130 }, fill: COLOR.paleBlue, line: { style: "solid", fill: "#BCD4E0", width: 1 } });
    addText(slide, "Recall 0.714", { left: 160, top: 446, width: 400, height: 42 }, { fontSize: "26pt", bold: true, color: COLOR.blue, alignment: "center" });
    addText(slide, "10 of 14 hotspots identified", { left: 160, top: 500, width: 400, height: 30 }, { fontSize: "16pt", color: COLOR.ink, alignment: "center" });
    slide.shapes.add({ geometry: "roundRect", position: { left: 684, top: 424, width: 470, height: 130 }, fill: "#F7E4DF", line: { style: "solid", fill: "#E2B2A7", width: 1 } });
    addText(slide, "Precision 0.018", { left: 718, top: 446, width: 400, height: 42 }, { fontSize: "26pt", bold: true, color: COLOR.red, alignment: "center" });
    addText(slide, "Too many false positives at 0.5", { left: 718, top: 500, width: 400, height: 30 }, { fontSize: "16pt", color: COLOR.ink, alignment: "center" });
    addText(slide, "Useful ranking, but not a precise positive classification rule", { left: 198, top: 596, width: 884, height: 42 }, { fontSize: "20pt", bold: true, color: COLOR.navy, alignment: "center" });
    setNotes(slide, 11);
  }

  // Slide 12
  {
    const slide = presentation.slides.add();
    addTitle(slide, "Conclusions and Limitations", 12);
    addSectionLabel(slide, "Main result", { left: 76, top: 142, width: 400, height: 28 });
    addText(slide, "0.433", { left: 76, top: 184, width: 310, height: 82 }, { fontSize: "48pt", bold: true, color: COLOR.orange });
    addText(slide, "RMSE for Forward-BIC OLS\nand Elastic Net", { left: 76, top: 274, width: 430, height: 88 }, { fontSize: "21pt", bold: true, color: COLOR.navy });
    addText(slide, "0.476 baseline", { left: 76, top: 388, width: 340, height: 44 }, { fontSize: "23pt", bold: true, color: COLOR.blue });
    addText(slide, "About 17% of out-of-fold Gi* variation explained", { left: 76, top: 452, width: 430, height: 80 }, { fontSize: "20pt", color: COLOR.ink });
    addSectionLabel(slide, "What remains unexplained", { left: 620, top: 142, width: 500, height: 28 });
    const limitations = [
      ["Missing context", "Land use, transit hubs, institutions, visitors, and daytime population"],
      ["Model error", "Rare positive Gi* extremes remain strongly underpredicted"],
      ["Spatial validity", "Residual dependence may remain across NTA boundaries"],
    ];
    let top = 188;
    for (const [heading, body] of limitations) {
      addText(slide, heading, { left: 620, top, width: 510, height: 34 }, { fontSize: "20pt", bold: true, color: COLOR.navy });
      addText(slide, body, { left: 620, top: top + 38, width: 520, height: 64 }, { fontSize: "16pt", color: COLOR.ink });
      top += 128;
    }
    slide.shapes.add({ geometry: "roundRect", position: { left: 92, top: 578, width: 1090, height: 70 }, fill: COLOR.navy, line: { fill: COLOR.navy, width: 0 } });
    addText(slide, "Arrest data reflect recorded events and institutional decisions. These results should not guide enforcement or label communities.", { left: 132, top: 594, width: 1010, height: 42 }, { fontSize: "16pt", bold: true, color: COLOR.white, alignment: "center" });
    setNotes(slide, 12);
  }

  for (const [index, slide] of presentation.slides.items.entries()) {
    const target = path.join(RENDER_DIR, `slide-${String(index + 1).padStart(2, "0")}.png`);
    await writeBlob(target, await presentation.export({ slide, format: "png", scale: 1 }));
  }

  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(CANDIDATE);

  const { finalizePresentation } = await import(pathToFileURL(path.join(SKILL_DIR, "container_tools", "artifact_tool_utils.mjs")).href);
  const result = await finalizePresentation({
    workspaceDir: ROOT,
    candidatePath: CANDIDATE,
    finalPath: FINAL,
    pythonExecutable: PYTHON,
    integrityValidatorPath: path.join(SKILL_DIR, "container_tools", "inspect_presentation_package_integrity.py"),
    layoutValidatorPath: path.join(SKILL_DIR, "container_tools", "inspect_presentation_layout_geometry.py"),
    layoutArgs: [
      "--expected-slide-size-emu", "12192000,6858000",
      "--validate-heading-fit",
      "--require-native-table-slide", "6",
      "--require-native-table-slide", "7",
      "--require-native-table-slide", "9",
      "--require-native-table-slide", "11",
    ],
    explicitTotalSlideCount: 12,
    requiredNativeTableOwnerSlides: [6, 7, 9, 11],
    requiredNativeChartOwnerSlides: [],
    fontPolicy: { basis: "design", families: ["Arial"] },
    verifyArtifactToolImport: true,
    receiptPath: RECEIPT,
  });

  console.log(JSON.stringify({ finalPath: result.finalPath, slideCount: presentation.slides.items.length, receiptPath: result.receiptPath }, null, 2));
}

build().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
