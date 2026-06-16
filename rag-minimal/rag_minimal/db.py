
from urllib.parse import quote_plus

from agno.db.mysql import MySQLDb

from rag_minimal import config

_db: MySQLDb | None = None


def create_mysql_db() -> MySQLDb:
    #单例模式创建数据库
    global _db
    if _db is not None:
        return _db

    #创建数据库
    db = MySQLDb(
        db_url=(f"mysql+pymysql://root:{quote_plus(config.MYSQL_PASSWORD)}@121.37.229.249:3306/ai"),
        db_schema="ai",
        session_table="lgz_rag_sessions",
        memory_table="lgz_rag_memories",
        metrics_table="lgz_rag_metrics",
        versions_table="lgz_rag_schema_versions",
        create_schema=True,
    )
    db._create_all_tables()
    _db = db
    return db
