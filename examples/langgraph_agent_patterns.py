"""用确定性的演示角色运行六种 LangGraph 协作模式。"""

import argparse
from operator import or_
from pprint import pprint
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send


# ---------------------------------------------------------------------------
# 模式 1：顺序流水线（Pipeline）—— writer 产出草稿，reviewer 审查并给出反馈；
# 条件边在「评审通过」或「达到修改次数上限」时终止，避免无限改稿循环。
# ---------------------------------------------------------------------------
class PipelineState(TypedDict, total=False):
    brief: str
    draft: str
    approved: bool
    feedback: str
    revisions: int
    max_revisions: int


def build_pipeline():
    def writer(state: PipelineState):
        # 首轮依据 brief 产出草稿，之后按 reviewer 的反馈增量修订。
        draft = state.get("draft")
        if draft is None:
            return {"draft": f"{state['brief']}。先进行小流量发布。", "revisions": 0}
        return {
            "draft": f"{draft}{state['feedback']}",
            "revisions": state["revisions"] + 1,
        }

    def reviewer(state: PipelineState):
        approved = "回滚" in state["draft"]
        return {
            "approved": approved,
            "feedback": "" if approved else "回滚时，将流量切回上一已验证版本。",
        }

    def after_review(state: PipelineState) -> Literal["writer", "__end__"]:
        # 通过评审或修改次数用尽即结束，这是流水线的终止条件。
        if state["approved"] or state["revisions"] >= state["max_revisions"]:
            return END
        return "writer"

    graph = StateGraph(PipelineState)
    graph.add_node("writer", writer)
    graph.add_node("reviewer", reviewer)
    graph.add_edge(START, "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges("reviewer", after_review)
    return graph.compile()


# 三个维度的固定分析结论，供并行与层级示例复用。
ANALYSIS = {
    "api": "请求可显式指定 Prompt 版本。",
    "storage": "按 Prompt 版本隔离缓存。",
    "operations": "发布后保留上一版本，以便回滚。",
}


# ---------------------------------------------------------------------------
# 模式 2：并行分发（Map-Reduce）—— dispatch 用 Send 把每个主题派发给独立的
# analyst 节点并行执行；findings 声明 or_（按 | 合并）作为 reducer，
# 使各并行分支能同时写入同一字段，最后由 synthesize 汇总。
# ---------------------------------------------------------------------------
class ParallelState(TypedDict, total=False):
    brief: str
    topics: list[str]
    # or_ 表示用 | 合并 dict：并行分支各自返回一部分，LangGraph 负责合并。
    findings: Annotated[dict[str, str], or_]
    summary: str


class AnalysisTask(TypedDict):
    brief: str
    task_id: str
    topic: str


def build_parallel():
    def dispatch(state: ParallelState):
        # Send 为每个主题单独发起一次 analyst 执行；主题为空时退化为直接汇总。
        return [
            Send(
                "analyst",
                {"brief": state["brief"], "task_id": str(index), "topic": topic},
            )
            for index, topic in enumerate(state["topics"])
        ] or ["synthesize"]

    def analyst(task: AnalysisTask):
        finding = ANALYSIS.get(task["topic"], "待补充该维度的证据。")
        return {"findings": {task["task_id"]: finding}}

    def synthesize(state: ParallelState):
        findings = state.get("findings", {})
        items = [
            f"{topic}：{findings.get(str(index), '结果缺失')}"
            for index, topic in enumerate(state["topics"])
        ]
        return {"summary": "\n".join([state["brief"], *items])}

    graph = StateGraph(ParallelState)
    graph.add_node("analyst", analyst, input_schema=AnalysisTask)
    graph.add_node("synthesize", synthesize)
    graph.add_conditional_edges(START, dispatch, ["analyst", "synthesize"])
    graph.add_edge("analyst", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# 模式 3：主管路由（Supervisor）—— supervisor 作为中枢，依据当前状态用
# Command(goto=...) 决定下一个节点；delegations 计数配合 max_delegations
# 上限，保证多角色协作时始终能收敛。
# ---------------------------------------------------------------------------
class SupervisorState(TypedDict, total=False):
    brief: str
    needs_review: bool
    max_delegations: int
    delegations: int
    proposal: str
    review: str
    status: str


def build_supervisor():
    def supervisor(
        state: SupervisorState,
    ) -> Command[Literal["researcher", "reviewer", "__end__"]]:
        action: Literal["researcher", "reviewer"]
        if not state.get("proposal"):
            action = "researcher"
        elif state["needs_review"] and not state.get("review"):
            action = "reviewer"
        else:
            return Command(update={"status": "complete"}, goto=END)
        if state.get("delegations", 0) >= state["max_delegations"]:
            # 委派次数达到上限：即使流程未走完也结束，状态标记为 partial。
            return Command(update={"status": "partial"}, goto=END)
        return Command(goto=action)

    def researcher(state: SupervisorState):
        return {
            "proposal": f"{state['brief']}。按版本发布，并保留上一版本。",
            "delegations": state.get("delegations", 0) + 1,
        }

    def reviewer(state: SupervisorState):
        return {
            "review": f"已审查「{state['proposal']}」。发布前验证旧版本可被重新启用。",
            "delegations": state.get("delegations", 0) + 1,
        }

    graph = StateGraph(SupervisorState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("researcher", researcher)
    graph.add_node("reviewer", reviewer)
    graph.add_edge(START, "supervisor")
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("reviewer", "supervisor")
    return graph.compile()


# ---------------------------------------------------------------------------
# 模式 4：层级团队（Hierarchy）—— 每个领域编译成一个子图，子图用独立的
# input/output schema 只向父图暴露 assignments 与 reports；父图把两个子图
# 作为节点并行执行，用扇入边等待两支团队都完成后汇总。
# ---------------------------------------------------------------------------
class DomainInput(TypedDict):
    assignments: dict[str, str]


class DomainOutput(TypedDict):
    # 只把完成的报告暴露给父图，工作过程中的中间字段留在子图内部。
    reports: Annotated[dict[str, str], or_]


class DomainState(DomainInput, DomainOutput, total=False):
    task: str
    finding: str


class HierarchyState(DomainInput, DomainOutput, total=False):
    brief: str
    final: str


def build_domain_team(domain: str):
    def lead_assign(state: DomainState):
        return {"task": state["assignments"][domain]}

    def worker(state: DomainState):
        return {"finding": f"{state['task']} → {ANALYSIS[domain]}"}

    def lead_accept(state: DomainState):
        return {"reports": {domain: state["finding"]}}

    graph = StateGraph(
        DomainState, input_schema=DomainInput, output_schema=DomainOutput
    )
    graph.add_node("lead_assign", lead_assign)
    graph.add_node("worker", worker)
    graph.add_node("lead_accept", lead_accept)
    graph.add_edge(START, "lead_assign")
    graph.add_edge("lead_assign", "worker")
    graph.add_edge("worker", "lead_accept")
    graph.add_edge("lead_accept", END)
    return graph.compile()


def build_hierarchy():
    def chief_assign(state: HierarchyState):
        return {
            "assignments": {
                "api": f"{state['brief']}的调用接口",
                "storage": f"{state['brief']}的版本存储",
            }
        }

    def chief_integrate(state: HierarchyState):
        reports = state["reports"]
        return {
            "final": f"{reports['api']}\n{reports['storage']}\n两组以同一版本 ID 衔接。"
        }

    graph = StateGraph(HierarchyState)
    graph.add_node("chief_assign", chief_assign)
    # 编译后的子图可以直接作为节点嵌入父图。
    graph.add_node("api_team", build_domain_team("api"))
    graph.add_node("storage_team", build_domain_team("storage"))
    graph.add_node("chief_integrate", chief_integrate)
    graph.add_edge(START, "chief_assign")
    graph.add_edge("chief_assign", "api_team")
    graph.add_edge("chief_assign", "storage_team")
    # 列表形式的扇入边：两支团队全部完成后才进入汇总节点。
    graph.add_edge(["api_team", "storage_team"], "chief_integrate")
    graph.add_edge("chief_integrate", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# 模式 5：对等协作（Peer-to-Peer）—— api 与 storage 两个对等节点通过共享的
# 消息列表协商缓存方案：storage 不断反提案，api 逐条确认；route_message 依据
# 最后一条消息决定下一个发言者，达成一致或消息数达到上限后由 finish 定论。
# ---------------------------------------------------------------------------
type PeerName = Literal["api", "storage"]


class PeerMessage(TypedDict):
    sender: PeerName
    recipient: PeerName
    version: int
    proposal: str
    accepted: bool


class PeerState(TypedDict, total=False):
    messages: list[PeerMessage]
    max_messages: int
    status: Literal["consensus", "unresolved"]


def build_peer_collaboration():
    def api_peer(state: PeerState):
        messages = state["messages"]
        if not messages:
            message = PeerMessage(
                sender="api",
                recipient="storage",
                version=1,
                proposal="只缓存最新版本。",
                accepted=False,
            )
        else:
            proposal = messages[-1]
            message = PeerMessage(
                sender="api",
                recipient="storage",
                version=proposal["version"],
                proposal=proposal["proposal"],
                accepted=True,
            )
        return {"messages": [*messages, message]}

    def storage_peer(state: PeerState):
        messages = state["messages"]
        message = PeerMessage(
            sender="storage",
            recipient="api",
            version=messages[-1]["version"] + 1,
            proposal="按版本缓存，并保留上一版本。",
            accepted=False,
        )
        return {"messages": [*messages, message]}

    def route_message(state: PeerState) -> Literal["api", "storage", "finish"]:
        # 路由同时挂在 START 与两个对等节点之后，作为所有轮次的统一调度点。
        messages = state["messages"]
        if len(messages) >= state["max_messages"]:
            return "finish"
        if not messages:
            return "api"
        last_message = messages[-1]
        return "finish" if last_message["accepted"] else last_message["recipient"]

    def finish(state: PeerState):
        messages = state["messages"]
        agreed = bool(messages and messages[-1]["accepted"])
        return {"status": "consensus" if agreed else "unresolved"}

    graph = StateGraph(PeerState)
    graph.add_node("api", api_peer)
    graph.add_node("storage", storage_peer)
    graph.add_node("finish", finish)
    graph.add_conditional_edges(START, route_message)
    graph.add_conditional_edges("api", route_message)
    graph.add_conditional_edges("storage", route_message)
    graph.add_edge("finish", END)
    return graph.compile()


class Proposal(TypedDict):
    text: str
    criteria_met: list[str]
    tradeoff: str


PROPOSALS = {
    "in_place": Proposal(
        text="覆盖当前 Prompt。",
        criteria_met=["易部署"],
        tradeoff="历史版本需要额外备份。",
    ),
    "versioned": Proposal(
        text="发布新版本，再切换线上标签。",
        criteria_met=["可回滚"],
        tradeoff="需要管理各消费者使用的版本。",
    ),
}


# ---------------------------------------------------------------------------
# 模式 6：辩论评审（Debate）—— 每个候选方案由一名 advocate 并行陈述，
# 再由其余方案的 advocate 交叉质疑；judge 只在恰好一个方案满足全部评审
# 标准时裁定胜出，否则宣布待决。
# ---------------------------------------------------------------------------
class DebateState(TypedDict, total=False):
    question: str
    criteria: list[str]
    proposals: Annotated[dict[str, Proposal], or_]
    objections: Annotated[dict[tuple[str, str], str], or_]
    verdict: str


class AdvocateInput(TypedDict):
    option: str
    question: str
    criteria: list[str]


class CritiqueInput(TypedDict):
    target: str
    proposal: Proposal
    challenger: str


def build_debate():
    def dispatch_proposals(state: DebateState):
        return [
            Send(
                "advocate",
                {
                    "option": option,
                    "question": state["question"],
                    "criteria": state["criteria"],
                },
            )
            for option in PROPOSALS
        ]

    def advocate(task: AdvocateInput):
        return {"proposals": {task["option"]: PROPOSALS[task["option"]]}}

    def publish_proposals(state: DebateState):
        # 对每个方案派发其余所有方案作为质疑者，形成两两交叉的辩论矩阵。
        return [
            Send(
                "critic",
                {"target": target, "proposal": proposal, "challenger": challenger},
            )
            for target, proposal in state["proposals"].items()
            for challenger in state["proposals"]
            if challenger != target
        ]

    def critic(task: CritiqueInput):
        key = (task["target"], task["challenger"])
        objection = f"{task['challenger']} 的异议：{task['proposal']['tradeoff']}"
        return {"objections": {key: objection}}

    def judge(state: DebateState):
        # criteria 是 proposals.criteria_met 的子集才算合格；
        # 必须恰好有一个合格方案，避免多个候选或零个候选时的模糊结论。
        eligible = [
            option
            for option, proposal in state["proposals"].items()
            if set(state["criteria"]) <= set(proposal["criteria_met"])
        ]
        if len(eligible) != 1:
            return {"verdict": "待决。需要补充证据以确认方案是否满足评审标准。"}
        winner = eligible[0]
        objections = [
            text
            for (target, _), text in sorted(state["objections"].items())
            if target == winner
        ]
        criteria = "、".join(state["criteria"])
        return {
            "verdict": "\n".join(
                [
                    f"选择「{state['proposals'][winner]['text']}」",
                    f"满足标准：{criteria}。",
                    *objections,
                ]
            )
        }

    graph = StateGraph(DebateState)
    graph.add_node("advocate", advocate, input_schema=AdvocateInput)
    # publish 是屏障节点：等 proposals reducer 合并完所有并行输出后再分发质疑。
    graph.add_node("publish", lambda _: {})
    graph.add_node("critic", critic, input_schema=CritiqueInput)
    graph.add_node("judge", judge)
    graph.add_conditional_edges(START, dispatch_proposals, ["advocate"])
    graph.add_edge("advocate", "publish")
    graph.add_conditional_edges("publish", publish_proposals, ["critic"])
    graph.add_edge("critic", "judge")
    graph.add_edge("judge", END)
    return graph.compile()


def main():
    brief = "设计云端 Prompt 发布方案"
    examples = {
        "pipeline": (build_pipeline, {"brief": brief, "max_revisions": 2}),
        "parallel": (
            build_parallel,
            {"brief": brief, "topics": ["api", "storage", "operations"]},
        ),
        "supervisor": (
            build_supervisor,
            {"brief": brief, "needs_review": True, "max_delegations": 2},
        ),
        "hierarchy": (build_hierarchy, {"brief": brief}),
        "peer": (build_peer_collaboration, {"messages": [], "max_messages": 4}),
        "debate": (
            build_debate,
            {"question": "如何发布云端 Prompt？", "criteria": ["可回滚"]},
        ),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pattern", nargs="?", choices=["all", *examples], default="all")
    args = parser.parse_args()
    selected = (
        examples if args.pattern == "all" else {args.pattern: examples[args.pattern]}
    )
    for name, (build, initial_state) in selected.items():
        print(f"\n=== {name} ===")
        pprint(build().invoke(initial_state), sort_dicts=False)


if __name__ == "__main__":
    main()
