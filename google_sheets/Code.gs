const SIGNALS_SHEET = 'Signals';
const PAPER_TRADES_SHEET = 'PaperTrades';

function onOpen() {
  SpreadsheetApp.getUi()
    .createMenu('Trading Workflow')
    .addItem('Sync OPEN Signals', 'syncOpenSignalsToPaperTrades')
    .addToUi();
}

function syncOpenSignalsToPaperTrades() {
  const spreadsheet = SpreadsheetApp.getActiveSpreadsheet();
  const signalsSheet = spreadsheet.getSheetByName(SIGNALS_SHEET);
  const paperTradesSheet = spreadsheet.getSheetByName(PAPER_TRADES_SHEET);

  if (!signalsSheet || !paperTradesSheet) {
    throw new Error('Missing Signals or PaperTrades sheet.');
  }

  const signals = getSheetRecords(signalsSheet);
  const paperTrades = getSheetRecords(paperTradesSheet);
  const openTradeIndex = buildOpenTradeIndex(paperTrades.records);

  const now = new Date();
  const signalHeader = signals.headerMap;
  const paperHeader = paperTrades.headerMap;

  signals.records.forEach((signal) => {
    const action = normalizeCell(signal.paper_trade_action);
    if (action !== 'OPEN') {
      return;
    }

    const syncStatus = normalizeCell(signal.paper_trade_sync_status);
    if (syncStatus === 'CREATED' || syncStatus === 'UPDATED_OPEN') {
      return;
    }

    const key = normalizeCell(signal.paper_trade_key) || normalizeCell(signal.symbol);
    if (!key) {
      writeSignalSyncResult(signalsSheet, signal.rowNumber, signalHeader, 'ERROR_NO_KEY', now);
      return;
    }

    const existingTrade = openTradeIndex[key];
    if (existingTrade) {
      updateOpenPaperTrade(paperTradesSheet, existingTrade.rowNumber, paperHeader, signal, now);
      writeSignalSyncResult(signalsSheet, signal.rowNumber, signalHeader, 'UPDATED_OPEN', now);
      return;
    }

    appendPaperTrade(paperTradesSheet, paperTrades.headers, paperHeader, signal, now);
    openTradeIndex[key] = { rowNumber: paperTradesSheet.getLastRow(), paper_trade_key: key };
    writeSignalSyncResult(signalsSheet, signal.rowNumber, signalHeader, 'CREATED', now);
  });
}

function getSheetRecords(sheet) {
  const values = sheet.getDataRange().getValues();
  if (!values.length) {
    return { headers: [], headerMap: {}, records: [] };
  }

  const headers = values[0].map((value) => String(value).trim());
  const headerMap = {};
  headers.forEach((header, index) => {
    headerMap[header] = index + 1;
  });

  const records = values.slice(1).map((row, index) => {
    const record = { rowNumber: index + 2 };
    headers.forEach((header, headerIndex) => {
      record[header] = row[headerIndex];
    });
    return record;
  });

  return { headers, headerMap, records };
}

function buildOpenTradeIndex(records) {
  const index = {};
  records.forEach((record) => {
    const key = normalizeCell(record.paper_trade_key);
    const status = normalizeCell(record.status);
    if (key && status === 'OPEN') {
      index[key] = record;
    }
  });
  return index;
}

function appendPaperTrade(sheet, headers, headerMap, signal, now) {
  const row = headers.map((header) => buildPaperTradeValue(header, signal, now));
  sheet.appendRow(row);
}

function updateOpenPaperTrade(sheet, rowNumber, headerMap, signal, now) {
  setCellIfPresent(sheet, rowNumber, headerMap, 'last_signal_date', signal.analysis_date);
  setCellIfPresent(sheet, rowNumber, headerMap, 'last_signal_score', signal.composite_score);
  setCellIfPresent(sheet, rowNumber, headerMap, 'last_signal_run_id', signal.signal_run_id);
  setCellIfPresent(sheet, rowNumber, headerMap, 'updated_at', now);
}

function writeSignalSyncResult(sheet, rowNumber, headerMap, status, now) {
  setCellIfPresent(sheet, rowNumber, headerMap, 'paper_trade_sync_status', status);
  setCellIfPresent(sheet, rowNumber, headerMap, 'paper_trade_sync_at', now);
}

function setCellIfPresent(sheet, rowNumber, headerMap, columnName, value) {
  const column = headerMap[columnName];
  if (!column) {
    return;
  }
  sheet.getRange(rowNumber, column).setValue(value);
}

function buildPaperTradeValue(header, signal, now) {
  switch (header) {
    case 'paper_trade_key':
      return signal.paper_trade_key || signal.symbol;
    case 'symbol':
      return signal.symbol;
    case 'status':
      return 'OPEN';
    case 'opened_from_signal_id':
      return signal.signal_id;
    case 'opened_from_signal_run_id':
      return signal.signal_run_id;
    case 'selection_bucket':
      return signal.selection_bucket;
    case 'setup_type':
      return signal.setup_type;
    case 'signal_date':
      return signal.analysis_date;
    case 'entry_zone_low':
      return signal.entry_zone_low;
    case 'entry_zone_high':
      return signal.entry_zone_high;
    case 'stop_loss':
      return signal.stop_loss;
    case 'profit_target':
      return signal.profit_target;
    case 'risk_pct':
      return signal.risk_pct;
    case 'reward_risk':
      return signal.reward_risk;
    case 'position_size_pct':
      return signal.position_size_pct;
    case 'last_signal_date':
      return signal.analysis_date;
    case 'last_signal_score':
      return signal.composite_score;
    case 'last_signal_run_id':
      return signal.signal_run_id;
    case 'notes':
      return signal.paper_trade_notes || '';
    case 'created_at':
      return now;
    case 'updated_at':
      return now;
    default:
      return '';
  }
}

function normalizeCell(value) {
  return String(value || '').trim().toUpperCase();
}
