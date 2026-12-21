"""Draws docs/architecture.png.

pip install diagrams   # needs Graphviz (`brew install graphviz`)
python docs/diagrams/architecture.py
"""

from pathlib import Path

from diagrams import Cluster, Diagram, Edge
from diagrams.aws.analytics import Athena
from diagrams.aws.compute import Lambda
from diagrams.aws.database import Dynamodb
from diagrams.aws.integration import SimpleNotificationServiceSns
from diagrams.aws.management import Cloudwatch
from diagrams.aws.ml import Bedrock
from diagrams.aws.network import CloudFront
from diagrams.aws.security import WAF
from diagrams.aws.storage import SimpleStorageServiceS3
from diagrams.onprem.client import User

OUT = Path(__file__).resolve().parents[1] / "architecture"
GRAPH = {"pad": "0.4", "nodesep": "0.9", "ranksep": "1.1", "splines": "spline"}
NODE = {"fontsize": "14"}
EDGE = {"fontsize": "13", "color": "#5f6b7a"}

with Diagram(
    "",
    filename=str(OUT),
    outformat="png",
    show=False,
    direction="TB",
    graph_attr=GRAPH,
    node_attr=NODE,
    edge_attr=EDGE,
):
    user = User("Category manager")

    with Cluster("Edge"):
        waf = WAF("WAF\nper-IP rate limit")
        cdn = CloudFront("CloudFront")

    with Cluster("us-west-2", graph_attr={"labeljust": "r"}):
        web = SimpleStorageServiceS3("Chat page\nstatic site\non S3")
        api = Lambda("Chat API\nFastAPI\nLangGraph")
        report = Lambda("Report\nanswer feedback\nby email")

        llm = Bedrock("Bedrock\ngpt-oss-120b\nCohere Embed v4")
        vectors = SimpleStorageServiceS3("S3 Vectors\n10-K passages\n ")
        athena = Athena("Athena\nsimulated sales\non S3")
        alarms = Cloudwatch("CloudWatch\nalarms\n ")
        state = Dynamodb("DynamoDB\nstate, 24-hour TTL\nreport count")
        mail = SimpleNotificationServiceSns("SNS\nreport email\n ")

    down = {"tailport": "s", "headport": "n"}
    user >> Edge(label="   HTTPS", **down) >> cdn
    waf - Edge(style="dashed", minlen="0") - cdn
    cdn >> Edge(label="/ (page)", **down) >> web
    cdn >> Edge(label="/chat", **down) >> api
    cdn >> Edge(label="/report", **down) >> report
    api >> Edge(tailport="se", headport="n") >> llm
    api >> Edge(tailport="sw", headport="n") >> vectors
    api >> Edge(tailport="sw", headport="n") >> athena
    api >> Edge(style="dashed", **down) >> alarms
    api >> Edge(tailport="se", headport="n") >> state
    report >> Edge(weight="10", **down) >> state
    report >> Edge(tailport="se", headport="n") >> mail
    web >> Edge(style="invis", weight="10") >> vectors
