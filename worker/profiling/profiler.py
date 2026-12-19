"""
DataProfiler unificato per Data Factory OS.
"""

from worker.profiling.hygiene import HygieneProfilerMixin
from worker.profiling.kpi import KPIProfilerMixin


class DataProfiler(HygieneProfilerMixin, KPIProfilerMixin):
    """
    Profilatore universale e robusto per dataset aziendali.
    Unisce la diagnostica di igiene (EDA 1) e il calcolo dei 5 KPI dinamici (EDA 2).
    """
    pass
