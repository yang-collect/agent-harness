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
    """构建顺序流水线图：writer 产出草稿、reviewer 评审，由条件边决定是否继续修订。

    writer 与 reviewer 依次串联，评审后在「通过」或「修改次数达到
    上限」时终止，返回编译好的图。
    """
    def writer(state: PipelineState):
        """流水线起草节点：首轮依据 brief 产出草稿，之后按反馈增量修订并累计轮次。"""
        # 首轮依据 brief 产出草稿，之后按 reviewer 的反馈增量修订。
        draft = state.get("draft")
        if draft is None:
            return {"draft": f"{state['brief']}。先进行小流量发布。", "revisions": 0}
        return {
            "draft": f"{draft}{state['feedback']}",
            "revisions": state["revisions"] + 1,
        }

    def reviewer(state: PipelineState):
        """流水线评审节点：检查草稿是否含「回滚」，给出通过与反馈意见。"""
        # 演示用确定性脚本：首轮草稿不含「回滚」必被驳回；writer 修订时拼入的
        # 反馈恰好含该关键词，使第二轮必然通过，循环最多一轮即终止。
        approved = "回滚" in state["draft"]
        return {
            "approved": approved,
            "feedback": "" if approved else "回滚时，将流量切回上一已验证版本。",
        }

    def after_review(state: PipelineState) -> Literal["writer", "__end__"]:
        """流水线终止条件：评审通过或修改次数用尽即结束，否则回到 writer 修订。"""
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
    """构建并行分发图：按主题并行派发 analyst 分析，最后由 synthesize 汇总。

    dispatch 用 Send 为每个主题发起独立的 analyst 执行，各分支结果经
    findings 字段上的 or_ reducer 合并后进入汇总，返回编译好的图。
    """
    def dispatch(state: ParallelState):
        """并行图入口调度：为每个主题生成 Send 派发 analyst，无主题时直接进入汇总。"""
        # Send 为每个主题单独发起一次 analyst 执行；主题为空时退化为直接汇总。
        return [
            Send(
                "analyst",
                {"brief": state["brief"], "task_id": str(index), "topic": topic},
            )
            for index, topic in enumerate(state["topics"])
        ] or ["synthesize"]

    def analyst(task: AnalysisTask):
        """并行分析节点：按主题取 ANALYSIS 的固定结论，写入以任务 ID 为键的 findings。"""
        finding = ANALYSIS.get(task["topic"], "待补充该维度的证据。")
        return {"findings": {task["task_id"]: finding}}

    def synthesize(state: ParallelState):
        """并行图汇总节点：把各主题结果按原顺序拼接到 brief 之后生成 summary。"""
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
    """构建主管路由图：supervisor 依据状态决定派发 researcher、reviewer 或结束。

    两个执行节点完成后都回到 supervisor，委派计数达到 max_delegations
    上限时强制收敛，返回编译好的图。
    """
    def supervisor(
        state: SupervisorState,
    ) -> Command[Literal["researcher", "reviewer", "__end__"]]:
        """主管路由节点：依次补齐 proposal 与 review，流程走完或次数用尽即结束。

        无 proposal 派发 researcher，有 proposal 待审派发 reviewer；达到
        委派上限以 partial 收尾，正常完成标记 complete。
        """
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
        """主管图执行节点：产出发布方案 proposal，并把委派计数加一。"""
        return {
            "proposal": f"{state['brief']}。按版本发布，并保留上一版本。",
            "delegations": state.get("delegations", 0) + 1,
        }

    def reviewer(state: SupervisorState):
        """主管图审查节点：对 proposal 出具审查意见，并把委派计数加一。"""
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
    """构建单个领域的子图：组长分发任务、工人执行、组长验收并上报。

    子图用独立的 input/output schema，只把 reports 暴露给父图；
    domain 指定本团队负责的领域键。
    """
    def lead_assign(state: DomainState):
        """领域子图组长节点：从 assignments 取出本领域的任务写入 task。"""
        return {"task": state["assignments"][domain]}

    def worker(state: DomainState):
        """领域子图工人节点：执行任务并把本领域分析结论写入 finding。"""
        return {"finding": f"{state['task']} → {ANALYSIS[domain]}"}

    def lead_accept(state: DomainState):
        """领域子图组长节点：把 finding 以领域名为键写入 reports 上报父图。"""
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
    """构建层级团队图：主管把任务分派给两个领域子图，完成后汇总最终结论。

    api 与 storage 两个编译后的子图作为节点并行执行，用扇入边等待
    两支团队全部完成后再进入 chief_integrate，返回编译好的图。
    """
    def chief_assign(state: HierarchyState):
        """层级图主管分发节点：把 brief 拆解为 api 与 storage 两个领域的任务。"""
        return {
            "assignments": {
                "api": f"{state['brief']}的调用接口",
                "storage": f"{state['brief']}的版本存储",
            }
        }

    def chief_integrate(state: HierarchyState):
        """层级图主管汇总节点：拼接两支团队的报告并补充衔接说明，生成 final。"""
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
    """构建对等协作图：api 与 storage 通过共享消息列表协商缓存方案。

    route_message 同时挂在 START 与两个对等节点之后统一调度发言
    顺序，达成一致或消息数达到上限后由 finish 定论，返回编译好的图。
    """
    def api_peer(state: PeerState):
        """对等节点 api：首轮发起缓存提案，之后对 storage 的反提案逐条确认。"""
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
        """对等节点 storage：对 api 的最新提案版本号加一并提出反提案。"""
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
        """对等图统一调度节点：依据最后一条消息决定下一个发言者或进入定论。

        消息数达到上限或最后一条已被接受时进入 finish；无消息时先由
        api 发言，否则轮到最后一条消息的接收方回应。
        """
        # 路由同时挂在 START 与两个对等节点之后，作为所有轮次的统一调度点。
        messages = state["messages"]
        if len(messages) >= state["max_messages"]:
            return "finish"
        if not messages:
            return "api"
        last_message = messages[-1]
        return "finish" if last_message["accepted"] else last_message["recipient"]

    def finish(state: PeerState):
        """对等图收尾节点：按最后一条消息是否被接受，把状态定为 consensus 或 unresolved。"""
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
    """构建辩论评审图：各方案 advocate 并行陈述、交叉质疑，最后由 judge 裁定。

    dispatch_proposals 派发陈述，publish 作为屏障等待 proposals 合并
    完成后再派发两两交叉的 critic 质疑，返回编译好的图。
    """
    def dispatch_proposals(state: DebateState):
        """辩论图入口调度：为每个候选方案生成 Send，派发对应 advocate 并行陈述。"""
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
        """辩论陈述节点：把自己负责方案的固定内容写入 proposals。"""
        return {"proposals": {task["option"]: PROPOSALS[task["option"]]}}

    def publish_proposals(state: DebateState):
        """辩论交叉调度：为每个方案派发其余方案的 advocate 作质疑者，形成两两交叉的辩论矩阵。"""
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
        """辩论质疑节点：以 target 与 challenger 组合为键，写入针对目标方案的异议。"""
        key = (task["target"], task["challenger"])
        objection = f"{task['challenger']} 的异议：{task['proposal']['tradeoff']}"
        return {"objections": {key: objection}}

    def judge(state: DebateState):
        """辩论裁定节点：只有恰好一个方案满足全部评审标准时宣布胜出，否则待决。

        胜出结论包含方案文本、满足的标准以及针对胜者的全部异议。
        """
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
            for (target, _), text in sorted(state.get("objections", {}).items())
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
    """解析命令行参数并运行选定的协作模式演示。

    默认运行全部六种模式；传入具体模式名则只运行对应一种，逐个构图、
    执行并打印最终状态。
    """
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
