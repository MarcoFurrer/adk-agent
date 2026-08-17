"""Tool registry for the ADK project-manager agent.

All tools are defined in domain-specific modules, mirroring the original
langgraph-agent/my_agent/tools/ layout. This module assembles the final `tools`
list consumed by root_agent.
"""

from common.access import get_current_datetime

from .context import get_project_context
from .project_tasks import list_my_projects, list_tasks, list_tasks_across_projects, update_task_progress, delete_task
from .project_users import list_project_users
from .files import display_report, list_files, read_file, upload_file
from .knowledge_base import (
    search_knowledge_base,
    search_lernmedien,
    search_knowledge_base_by_project,
)
from .building import propose_building_objects, get_project_components, propose_measurement_update
from .ui_forms import (
    propose_tasks,
    generate_docx,
    generate_conversion_ui,
    generate_offer_comparison_ui,
    generate_hours_journal,
    generate_abnahme_protokoll,
    generate_bauprotokoll,
)
from .materialofferten_tool import compare_materialofferten
from .werkvertrag_excel_tool import parse_werkvertrag_grobkategorie
from .eisenlisten import eisenlisten_sync
from .image_generation import generate_image
from .immo_bilder import erstelle_immo_bilder, erstelle_immo_bilder_ausgeraeumt
from .dashboard import show_project_dashboard, gather_project_data, generate_project_dashboard

tools = [
    get_current_datetime,
    get_project_context,
    list_my_projects,
    list_tasks,
    list_tasks_across_projects,
    list_project_users,
    update_task_progress,
    delete_task,
    display_report,
    list_files,
    read_file,
    propose_tasks,
    propose_building_objects,
    upload_file,
    generate_docx,
    search_knowledge_base,
    search_lernmedien,
    search_knowledge_base_by_project,
    generate_conversion_ui,
    generate_offer_comparison_ui,
    get_project_components,
    propose_measurement_update,
    show_project_dashboard,
    generate_hours_journal,
    generate_abnahme_protokoll,
    generate_bauprotokoll,
    generate_image,
    erstelle_immo_bilder,
    erstelle_immo_bilder_ausgeraeumt,
    eisenlisten_sync,
    compare_materialofferten,
    parse_werkvertrag_grobkategorie,
]
