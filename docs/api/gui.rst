GUI entry points
================

.. currentmodule:: asymmetry.gui

The desktop application is a PySide6 front end built on top of
:mod:`asymmetry.core`. The end-user reference lives in
:doc:`/reference/gui_usage`; this page documents the public launch and
project-shell entry points.

Application launcher
--------------------

.. automodule:: asymmetry.gui.app
   :members: main

Project shell
-------------

.. autoclass:: asymmetry.gui.shell.ProjectShell
   :members: pages, current_page, add_project, open_project, open_projects, close_page
   :show-inheritance:

Main window
-----------

.. autoclass:: asymmetry.gui.mainwindow.MainWindow
   :members: dirty_changed, collect_project_state, restore_project_state
   :show-inheritance:
