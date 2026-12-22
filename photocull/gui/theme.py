"""浅色主题样式表。"""

STYLE = """
QWidget {
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
    color: #1f2329;
}
QMainWindow, QWidget#Root { background: #f4f6f9; }
QFrame#Card {
    background: #ffffff;
    border: 1px solid #e3e6eb;
    border-radius: 8px;
}
QFrame#MergeBar {
    background: #ffffff;
    border: 1px solid #e3e6eb;
    border-radius: 8px;
}
QLabel#Title { font-size: 15px; font-weight: 600; }
QLabel#Section { font-size: 13px; font-weight: 600; color: #38404d; }
QLabel#Hint { color: #8a93a3; }
QLabel#MergeText { color: #38404d; }
QPushButton {
    background: #ffffff;
    border: 1px solid #d7dbe2;
    border-radius: 6px;
    padding: 6px 14px;
}
QPushButton:hover { border-color: #2f6fed; color: #2f6fed; }
QPushButton:focus, QComboBox:focus, QLineEdit:focus {
    border: 2px solid #2f6fed;
}
QPushButton:disabled { color: #a8b0bd; border-color: #e6e9ee; }
QPushButton#Primary {
    background: #2f6fed;
    border: none;
    color: #ffffff;
    font-weight: 600;
    padding: 8px 20px;
}
QPushButton#Primary:hover { background: #1f5cd6; color: #ffffff; }
QPushButton#Primary:disabled { background: #a9c0f5; }
QPushButton#Danger { color: #d93026; }
QPushButton#Danger:hover { border-color: #d93026; }
QPushButton:checked { background: #e8f0ff; border-color: #2f6fed; color: #2f6fed; }
QComboBox, QLineEdit {
    background: #ffffff;
    border: 1px solid #d7dbe2;
    border-radius: 6px;
    padding: 5px 8px;
    min-height: 18px;
}
QComboBox::drop-down { border: none; width: 18px; }
QTableWidget, QListWidget, QTextBrowser {
    background: #ffffff;
    border: none;
    gridline-color: #eef1f4;
}
QTableWidget::item { padding: 4px; }
QTableWidget::item:selected { background: #e8f0ff; color: #1f2329; }
QHeaderView::section {
    background: #f7f8fa;
    border: none;
    border-bottom: 1px solid #e3e6eb;
    padding: 7px 6px;
    color: #5b6472;
    font-weight: 600;
}
QListWidget::item { padding: 4px; border-radius: 6px; }
QListWidget::item:selected { background: #e8f0ff; }
QFrame#Panel {
    background: #ffffff;
    border: 2px solid #e3e6eb;
    border-radius: 10px;
}
QFrame#Panel[active="true"] { border-color: #2f6fed; }
QLabel#Badge {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #e3e6eb;
    border-radius: 10px;
    padding: 3px 10px;
    color: #38404d;
}
QLabel#Peak {
    background: #fff4d6;
    border: 1px solid #f0c36b;
    border-radius: 10px;
    padding: 3px 10px;
    color: #8a5b00;
    font-weight: 600;
}
QSplitter::handle { background: transparent; }
QTabWidget::pane { border: none; }
QTabBar::tab {
    padding: 9px 20px;
    background: transparent;
    color: #5b6472;
}
QTabBar::tab:selected { color: #2f6fed; border-bottom: 2px solid #2f6fed; }
QScrollBar:vertical { width: 10px; background: transparent; }
QScrollBar::handle:vertical { background: #d5dae2; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QStatusBar { background: #ffffff; color: #8a93a3; }
QToolTip { background: #1f2329; color: #ffffff; border: none; padding: 6px; }
"""
