# A Low-Cost AI-Powered Skin Analysis and Conversational Recommendation System for Personalized Aesthetic Dermatology

**Author:** MSc Internship Student, Universite Grenoble Alpes  
**Affiliation:** Master Internship Project in Artificial Intelligence and Aesthetic Dermatology  
**Target style:** Journal of Cosmetic Dermatology, original article format  

## Abstract

**Background:** Aesthetic dermatology clinics increasingly require scalable tools for customer
profiling, remote consultation support, and personalized skincare recommendations. Most
computer vision systems focus on image classification alone, while real cosmetic advice also
depends on symptoms, treatment history, allergies, budget, and user goals.

**Objective:** This project designed and implemented a low-cost AI-powered skin analysis and
conversational recommendation system for aesthetic dermatology. The objective was to support
customer pre-consultation, acne severity screening, skin concern detection, and personalized
non-diagnostic guidance through a deployable web application.

**Methods:** The system was built with Python and Streamlit. A modular image analysis layer
estimates acne severity with ACNE04-style grade labels and scores visible concerns
(acne, redness, pores), while cosmetic skin type is retained only as an auxiliary heuristic
hint for recommendation rules. A transfer-learning pipeline using EfficientNet-B0 or ResNet50 was
implemented for future labeled datasets, while the deployable demo uses a deterministic
color-texture heuristic to remain reproducible without long model training. The conversational
layer was upgraded to a Skills-Agent architecture with reusable skills, specialist Agents,
deterministic task routing, optional LLM-driven tool calling, lightweight execution planning,
structured tool evidence, two-layer memory, vector-based long-term retrieval, graceful LLM
fallback, and YAML-based runtime constraints.

**Results:** The prototype provides an end-to-end workflow including image upload, customer
questionnaire, concern scoring, Agent routing, traceable specialist execution, recommendation
export, and evaluation reporting. Demonstration evaluation produced image-classification
metrics and Agent workflow metrics. On five deterministic Agent cases, route accuracy, safety
recall, and response completeness were each 1.00, with average response latency below 0.01
seconds in the local rule-based implementation. On ACNE04 fold 0, EfficientNet-B0 achieved the
best validation macro F1 of 0.7521 for acne severity classification, outperforming the ResNet50
baseline.

**Conclusion:** The project demonstrates that a practical AI skincare assistant can be built at
low cost by integrating lightweight image analysis, structured customer profiling, and a
safety-bounded conversational Agent. Further work should replace the demo heuristic with
expert-labeled clinical or customer-approved data and validate recommendations with
dermatology professionals.

**Keywords:** artificial intelligence; cosmetic dermatology; skin analysis; conversational
agent; personalized skincare; Streamlit; transfer learning.

## 1. Introduction

Artificial intelligence is increasingly used in dermatology for image classification, lesion
triage, patient education, and workflow support. In aesthetic and cosmetic dermatology, AI is
also relevant for skin quality assessment, product recommendation, and personalized treatment
planning [1,6]. However, customer-facing use cases differ from classical disease classification:
customers usually ask practical questions such as which routine to follow, whether redness is
normal, how to reduce acne or pores, and whether clinic treatment is necessary.

The internship objective was to apply AI techniques to real business problems in aesthetic
dermatology. The company need can be summarized as follows: reduce repetitive manual
consultation work, collect structured customer information before appointments, provide
consistent first-line advice, and identify customers who require professional assessment. A
web-based AI assistant can support this workflow if it is inexpensive to deploy, understandable
to staff, and careful about medical safety.

This project therefore shifts the emphasis from pure model training to deployable AI system
design. The proposed system integrates image analysis, a customer questionnaire, a
recommendation engine, and a conversational Agent. The system does not claim to diagnose
skin disease. Instead, it provides educational, personalized aesthetic guidance and flags cases
that may require dermatologist review.

## 2. Materials and Methods

### 2.1 System Design

The application follows a modular architecture. The Streamlit interface receives an image and
customer profile. The image analysis module estimates acne severity, scores skin concerns,
and keeps cosmetic skin type as an auxiliary hint. The profile module records user goals, symptoms, allergies, duration, current
routine, budget, and preference for home care or clinic services. The Agent layer combines
these signals with safety rules, a small product/treatment catalog, memory, and runtime
constraints.

The architecture was designed for low-cost deployment. Streamlit was selected because it
allows rapid creation of a usable demo with Python-only code. The system can be deployed on a
local machine, a clinic workstation, or a cloud platform. The logic is deterministic by
default, which makes the prototype reproducible for academic evaluation, while an optional
LLM-driven AgentLoop demonstrates how the same system can support dynamic tool selection. The
design mirrors modern Agent engineering: tools are separated into skills, tasks are routed to
specialist Agents, and each Agent returns traceable thought-action-observation steps.
The manuscript structure follows the broad original-article style expected in cosmetic
dermatology journals [7].

```mermaid
flowchart LR
    UserInput["Image and Profile"] --> ImageAnalysis["Image Analysis"]
    UserInput --> MemoryManager["Memory Manager"]
    ImageAnalysis --> Router["Router"]
    MemoryManager --> Router
    Router --> SwarmRunner["Single Agent or Swarm"]
    SwarmRunner --> AgentLoop["AgentLoop"]
    LLMClient["Optional LLMClient"] --> AgentLoop
    AgentLoop --> ToolRegistry["ToolRegistry"]
    ToolRegistry --> Skills["Local Skills"]
    Skills --> SharedContext["SharedContext"]
    SharedContext --> FinalResponse["Final Response"]
```

### 2.2 Image Analysis

The image analysis module exposes a stable function that returns structured results:
ACNE04-style acne severity grade, confidence, auxiliary skin-type hint, concern scores, image
quality flags, and technical notes. For the demonstration system, the module uses image
brightness, contrast, redness, saturation, and texture features. These features are used to
estimate acne severity and three common concerns: acne, redness, and pores. Cosmetic skin type
is retained as a secondary heuristic signal for routine and product rules rather than as a
validated trained model output.

This heuristic is not presented as a clinical classifier. It is a deployment placeholder that
allows the web application, Agent, and report workflow to be evaluated while avoiding
unsupported claims about model accuracy. The deployable application also includes an optional
PyTorch/Hugging Face skin-type backend. For acne-specific model development, the repository now
includes a research-mode PyTorch fine-tuning pipeline that supports EfficientNet-B0 and
ResNet50. The pipeline uses ImageFolder-formatted train, validation, and test splits, ImageNet
pretrained backbones, validation macro F1 model selection, early stopping, learning-rate
scheduling, class weighting, focal loss, weighted sampling, label smoothing, confusion-matrix
visualization, and JSON/CSV metric artifacts. This separates deployable heuristic inference
from supervised experiments on labeled acne data [4,5].

EfficientNet-B0 and ResNet50 were selected as training models in this work. EfficientNet-B0 is
a lightweight convolutional architecture that uses compound scaling to balance network depth,
width, and input resolution, making it suitable for a low-cost prototype where inference
efficiency matters [14]. ResNet50 was included as a classical convolutional baseline because
residual connections are widely used to train deeper image-recognition networks and remain a
common reference architecture in medical imaging experiments [15]. For both backbones,
ImageNet-pretrained weights were loaded and the final classification layer was replaced with a
four-class output head corresponding to ACNE04 acne grades from `grade_0` to `grade_3`.

The acne-severity fine-tuning experiments were conducted on an AutoDL cloud instance with
Python 3.12, PyTorch 2.5.1, CUDA 12.4, one NVIDIA RTX 4090 GPU with 24 GB VRAM, and 16 Intel
Xeon Gold 6430 vCPUs. This environment was used only for supervised model training. The
Streamlit prototype can still run locally without GPU acceleration in deterministic mode.

### 2.3 Data Sources and Dataset Limitations

Several public datasets are relevant for dermatology AI research. The SCIN dataset provides
over 10,000 crowdsourced dermatology images with dermatologist labels and skin tone metadata
[2]. Fitzpatrick17k provides clinical dermatology images annotated with Fitzpatrick skin type
and is useful for fairness discussion [3]. ACNE04 provides acne severity and lesion-count
annotations and is the most suitable public dataset for the acne-related part of this project
[4,5]. In the
current experiment, the ACNE04 Classification archive was converted into an ImageFolder
dataset with four labels, `grade_0` to `grade_3`, using the official fold-0 train/test split
and an internal stratified validation split.

We originally aimed to predict skin types as dry, oily and combination, but the limitation is that public datasets rarely contain direct labels for cosmetic skin types such as dry, oily, combination, and sensitive. These labels are often subjective and depend on symptoms, environmental factors, skincare products, and professional assessment. In addition, the explicit consent and privacy anonymization prevents data collection from most customers. For the above reasons, the project separates deployable workflow demonstration from future
supervised training. If customer data is collected, explicit consent, anonymization, and
professional labeling are required.

### 2.4 Skills-Agent and Dynamic AgentLoop Architecture

The Agent was designed to reproduce the useful behavior of a skincare consultation assistant
while keeping the engineering workflow traceable and reproducible. The final implementation
uses a two-layer Skills-Agent architecture with optional LLM-driven tool calling [12,13]. The lower
layer contains reusable skills for profile recording and normalization, routine generation, product
matching, risk assessment, follow-up questions, and educational research notes. These skills
are deliberately implemented as local Python functions in the prototype so that the system can
be evaluated without relying on external APIs. The upper layer contains three specialist
Agents:

- `ConsultationAgent` for routine planning and follow-up questions.
- `ProductAgent` for catalog-aware product or clinic suggestions.
- `SafetyAgent` for red-flag screening and cautious interpretation.

The public `SkinCareAgent` facade preserves a simple interface for the Streamlit application.
For each request, a deterministic router selects either a single Agent or a small swarm. The
router considers the user question, symptoms, preference for home care or clinic services,
red-flag terms, memory context, and image quality flags. When more than one specialist is
required, worker Agents are executed concurrently with a thread pool. A shared Swarm context
records subtasks and Agent contributions. The coordinator creates explicit subtasks before
dispatching them to worker Agents, and each worker processes its assigned subtask before
writing a contribution back to the shared context. Thread locks protect shared dictionaries
and lists because multiple worker Agents may write to the same context at the same time.

The router also reports a heuristic routing confidence score, which is not a calibrated
probability. it aggregates explicit routing signals such as safety keywords, product terms, clinic terms, routine terms, profile preference, memory safety cues, and image-quality
warnings. Now it is a rule-based router, insead of LLM as a router or a trained probablity.
Because we don't have enough time and resources to preapre data like user questions 
and label which agents to use manually.

The Agent runtime follows three engineering components commonly used in tool-augmented LLM
systems: an `LLMClient`, an `AgentLoop`, and a `ToolRegistry` [12,13]. The `LLMClient` is a
minimal chat client. It is responsible only for sending messages and tool
schemas to an external model and receiving text or tool-call responses. The `AgentLoop`
implements the dynamic reasoning process: it provides the LLM with the current profile, image
analysis result, memory context, available tools, and a lightweight `LoopPlan`; receives a
selected tool name and arguments; executes the selected local tool through the registry; then
returns structured tool evidence to the LLM for final specialist synthesis. The `ToolRegistry`
stores `ToolSpec` objects, where each tool has a name, description, executable handler, and
optional JSON parameter schema. Thus, the LLM may choose a tool, but in this prototype the actual execution always remains under local program control.

The distinction between tools and skills is architectural. A skill is the local business
capability, such as routine generation or product matching. A tool is the Agent-facing wrapper
around that capability. In the prototype, each `ToolSpec` binds a tool name to a skill handler.
For example, the `recommend_routine` tool points to the local `recommend_routine_skill`
function. This design allows the same skill implementation to be used both by deterministic
Agents and by an LLM-driven AgentLoop. It also makes future replacement straightforward: a
simple rule-based skill can later be replaced by a database query, PyTorch model inference,
retrieval-augmented knowledge search, or external clinic API call without changing the Agent
interface.

The base worker abstraction is `BaseSpecialistAgent`, which is equivalent to a lightweight
`BaseAgent`. It stores stable dependencies such as constraints, the tool registry, and the
optional LLM client. Runtime inputs such as customer profile, image analysis result, user
message, memory context, and shared Swarm context are passed to `run()` rather than stored at
initialization time. This avoids stale state across users and keeps thread-pool execution
safer. In LLM mode, the worker first enters `_run_dynamic_loop()`. If no LLM client is
available, the worker falls back to a deterministic skill sequence. The implementation also
catches LLM service unavailability and records an `llm_fallback` trace before using the local
rule-based path. This fallback mechanism keeps the system more robust.

The dynamic loop follows a tool-first policy for specialist workers. Although general-purpose
LLM applications often allow the model either to answer directly or call tools, this project
requires each worker Agent to execute at least one local tool before producing a final
specialist summary. If the LLM returns a direct answer before using any tool, the loop
automatically executes the worker's required default tool: `recommend_routine` for
`ConsultationAgent`, `product_match` for `ProductAgent`, and `risk_assessment` for
`SafetyAgent`. The resulting observation is then sent back to the LLM. This prevents a worker
from bypassing image analysis, safety rules, product data, or memory-derived constraints.

Before each dynamic loop, the system constructs a lightweight `LoopPlan`. The plan records the
specialist objective, the allowed tool names, the required default tool, and evidence needs for
the final summary. In the current prototype, this plan is used as planning context for the LLM
rather than as a full execution controller. The hard execution constraint is still implemented
through the required-tool policy. This keeps the design simple and stable while exposing a
clear extension point for future complexity scoring, required tool sequencing, evidence
validation, and stop conditions.

Tool observations are returned to the LLM as structured JSON rather than plain strings. Each
observation includes the tool name, a concise observation message, an evidence dictionary, the
payload type, and a serializable payload. For example, the routine tool returns both a
structured recommendation plan and evidence fields such as acne severity, auxiliary skin-type
hint, confidence, top concerns, routine step counts, clinic-option count, caution count, and
image quality flags. The product tool returns matched product names, categories, reasons,
budget, skin-type hint, and concern evidence. After a tool has executed, the loop appends an explicit final-synthesis
instruction requiring the LLM to generate a concise specialist summary grounded only in the
tool evidence. This allows the LLM to synthesize a richer response from machine-readable
evidence while keeping the source of each recommendation traceable.

Specialist Agents execute at most two tool calls by default. This limit prevents tool-calling
loops, controls latency and cost, and keeps each worker's responsibility narrow. The current
limit matches the prototype design: consultation uses routine and follow-up tools, product
selection uses matching and educational-note tools, and safety review uses risk assessment and
educational-note tools. In a production system, this limit could be made configurable by
Agent type or question complexity.

The workflow performs four steps:

1. Collect customer context from the profile and optional free-text question.
2. Check safety rules for red flags such as bleeding, infection, pus, painful lesions, rapid
   mole changes, fever, swelling, or burns.
3. Combine image predictions with customer goals and budget.
4. Generate a personalized recommendation including routines, products, clinic options,
   cautions, and follow-up questions.

This design is suitable for a thesis prototype because every recommendation can be traced
back to explicit routing decisions, tool calls, structured observations, and safety repairs.
The deterministic path provides stable local evaluation, while the LLM path demonstrates how
the same Skills-Agent system can be extended into a dynamic tool-calling Agent without
removing safety constraints or explainability.

### 2.5 Memory Architecture

Memory is a central component of conversational Agent systems because user requests are rarely
self-contained. In aesthetic dermatology, a customer may first describe redness, later ask
whether a serum is appropriate, and only afterwards mention fragrance intolerance or a current
retinoid routine. A stateless assistant would treat each message independently and might
therefore provide advice that is inconsistent with earlier information. The memory design in
this prototype addresses this limitation by separating short-term conversational continuity from
long-term information retrieval [8-10].

The implemented memory system follows a multi-layer architecture inspired by cognitive memory
models. The active image and questionnaire inputs act like sensory evidence for the current
turn. Short-term memory functions as working memory: it represents the active consultation
session, stores recent user and assistant messages, maintains a structured summary of the
current customer profile, and is shared by all specialist Agents through the public
`MemoryManager` interface. This layer is used to support multi-turn coherence: if the user asks
a follow-up question such as "Can I use this product?", the system can still access previous
details about skin type, symptoms, allergies, current routine, budget, and safety flags. The
long-term layer persists condensed session records across consultations. Long-term memory is
used not to replay complete conversations, but to retrieve previous cases that may be useful
for future recommendations.

This separation follows a common pattern in modern Agent and retrieval-augmented systems
[8-10].
Short-term memory is analogous to dialogue state or working memory: it is immediately
available, small, and session-specific. Long-term memory is closer to episodic memory: it
stores compressed summaries of past interactions and supports similarity-based retrieval when
a new case resembles a previous one. This design reduces context length while preserving
information that is clinically important or commercially relevant, such as 
product intolerance, acne history, or safety-related symptoms.

In the prototype implementation, short-term memory is represented by a session-level singleton
managed through `MemoryManager.for_session()`. Each session receives one memory manager, and
all worker Agents access the same memory context. This design prevents individual specialist
Agents from maintaining inconsistent private histories. Each completed turn records the user
message and assistant response, then updates a structured summary. The summary contains acne
severity history, skin-type hints, recurring concerns, allergies, current routine, disliked
products, safety flags, preferences, and open questions. The use of a structured summary makes
the memory explainable: the Streamlit web interface can display exactly what the system has
retained, rather than hiding state inside a prompt.

To control context growth, the short-term memory includes a compression component.
The compressor applies three operations. First, exact duplicate messages are removed using a
hash of the normalized role and content. Second, low-value conversational acknowledgements
such as "ok", "thanks", and similar short replies are filtered when the message count exceeds
the configured threshold. Third, near-duplicate messages are detected using TF-IDF vectors and
cosine similarity [11]. When two messages from the same role are highly similar, the newer message
is retained and the older one is removed. This implements a simple form of entropy management:
memory capacity is reserved for information that adds new context rather than repeated text.

Long-term memory is implemented as an append-only JSONL store. Each persisted record contains
a unique memory identifier, session identifier, timestamp, summary text, structured summary,
tags, safety level, source turn identifiers, memory type, and importance score. The memory type
distinguishes episodic memory from semantic memory. Episodic records represent dynamic events
or consultation episodes, such as a recent breakout or a question about a specific product.
Semantic records represent more stable user facts, such as allergies, pregnancy or medication
notes, recurring concerns, and routine preferences. This separation reduces retrieval noise:
stable safety-relevant facts can remain influential, while transient events can naturally lose
weight over time.

This format is a simple one, because it does not require external infrastructure. This JSONL store interface could be replaced by a production database, cloud memory
service, knowledge graph, or vector database without changing the Agent layer.

Retrieval from long-term memory is performed by a lightweight time-aware vector index. During
context retrieval, the system builds a bounded query from multiple sources: the current user
message, safety flags, allergies, disliked products, profile goals, symptoms, pregnancy or
medication notes, acne severity, auxiliary skin-type hint, top image concerns, and the
structured short-term summary. This multi-source feature fusion allows textual dialogue,
structured profile fields, and image-analysis outputs to jointly influence retrieval. The
query is compressed by priority and capped in length so that high-value health and preference
signals are retained while long free-text notes do not dominate the retrieval input.

The long-term store is then read, and the vector index is refreshed with the latest records.
The index converts record text into TF-IDF vectors and computes semantic similarity using
cosine similarity [11]. The final retrieval score combines semantic similarity with a recency
weight and the record importance score. Recent memories are therefore favored over old
memories when their semantic similarity is comparable, while high-importance facts such as
pregnancy, allergy, medication, or red-flag symptoms can remain retrievable even when they are
not the newest record. A safety-floor mechanism further protects critical health memories:
records marked as allergy, pregnancy/medication, or red-flag safety information receive a
minimum retrieval score even when semantic similarity is low. This prevents clinically relevant
constraints from being lost only because the current wording differs from the original user
message or because the memory is old. The top retrieved memories are returned as part of a `MemoryContext`,
together with recent messages and the structured short-term summary. In this way, long-term
memory acts as a retrieval engine for past experience rather than as a raw conversation log.

This design also follows the motivation of retrieval-augmented generation in health-adjacent
settings. By retrieving grounded user-specific context before routing and response generation,
the Agent can reduce unsupported assumptions, maintain continuity across follow-up questions,
and provide safer personalized advice [8]. The retrieved memories do not replace professional
medical knowledge or clinical validation, but they help constrain the assistant to information
that was actually observed or declared in previous interactions.

The memory context is injected before routing and specialist execution. This allows the router
to consider previous safety terms or product intolerance when selecting Agents, and allows
specialist Agents to refer to relevant historical information in their summaries. For example,
if prior memory contains fragrance irritation, product suggestions can be made more cautious
even when the current user question is brief. If previous memory contains safety-related
flags, the system can route the case to `SafetyAgent` even when the new message does not
repeat all symptoms.

The current implementation persists long-term records after completed turns to ensure that
the Streamlit demonstration retains useful information even without an explicit session-end
event. A stricter production design could separate these actions: ordinary turns would update
only short-term memory, while long-term memory would be written when the user ends a
consultation, starts a new analysis, reaches a checkpoint, or provides high-value information
such as allergies, pregnancy or medication status, product intolerance, or red-flag symptoms.
This distinction is important because not every message deserves permanent storage.

Several privacy and safety considerations follow from the memory design. Memory records may
contain sensitive health-related information, including skin images indirectly through
analysis summaries, symptoms, medication status, or treatment history. Therefore, a deployed
system should minimize stored content, obtain explicit consent, define retention limits, and
allow users to delete remembered information. For this academic prototype, the memory store is
local and inspectable, and the system stores summaries rather than raw images or full
conversation transcripts.

Overall, the memory architecture supports four objectives. First, it improves conversational
continuity within a session. Second, it enables cross-session retrieval of similar historical
cases. Third, it makes retrieval more clinically sensible by considering recency and
importance. Fourth, it keeps the Agent workflow explainable by exposing recent messages,
structured summary fields, retrieved long-term memories, memory types, and compression
statistics in the user interface. These properties are especially important for aesthetic
dermatology, where advice must consider subjective goals, product history, and safety
constraints rather than image features alone.

### 2.6 Constraint System

Runtime constraints are defined in `configs/agent_constraints.yaml`. The file specifies which
skills each specialist Agent may call. At runtime, the constraint layer validates skill calls
and repairs final output when required. If the disclaimer is missing, it is automatically
added. If red-flag symptoms are detected but the final response lacks professional escalation
language, the system appends a dermatologist or clinician warning.

### 2.7 Recommendation Engine

The recommendation engine maps skin type and concerns to practical advice. For example, dry
skin receives barrier-supporting and hydrating steps, oily skin receives lightweight
non-comedogenic care, sensitive skin receives fragrance-free and patch-test guidance, and
combination skin receives zone-specific advice. Concern rules add acne, redness, and pore
recommendations. A small CSV catalog provides product and clinic suggestions matched by skin
type, concern, and budget.

The output is intentionally conservative. It recommends gradual introduction of active
ingredients, sunscreen use, barrier protection, and professional escalation when needed. It
does not recommend professional prescription treatment or diagnose medical disease.

### 2.8 Evaluation

The repository includes an evaluation script that accepts model predictions in CSV format and
produces precision, recall, F1-score, and a confusion matrix. A second evaluation script measures deterministic Agent engineering behavior:
route accuracy, safety recall, response completeness, latency, and trace-step counts. For a
final clinical or commercial evaluation, the system should be tested on an expert-labeled
validation dataset and reviewed across skin tones, age groups, lighting conditions, camera
types, and real user conversations.

### 2.9 Ethics, Privacy, and Safety

Skin images are personal data and may reveal sensitive health information. The prototype does
not upload images to an external server by default. If deployed commercially, the company
should implement consent forms, data minimization, encryption, retention limits, and clear
terms explaining that the tool is not a medical diagnostic system. The system includes safety
rules to detect red flags and recommend professional review.

## 3. Results

### 3.1 Deployable Web Application

The implemented Streamlit demo allows a customer or clinic staff member to upload a skin
image, fill in profile information, ask a question, and receive a personalized response. The
interface displays acne severity, concern scores, image quality warnings, and technical
notes. The recommendation can be downloaded as Markdown for customer records or consultation
preparation.

### 3.2 Example Workflow

A typical use case is an acne-prone customer with oily or combination skin. The image module
scores acne and pores, while the questionnaire captures duration, current products, and
budget. The Agent suggests a gentle cleanser, lightweight moisturizer, sunscreen, gradual use
of salicylic acid, and possible clinic options such as extraction or LED therapy. If the user
mentions painful swelling or infection signs, the system changes tone and recommends clinical
assessment before cosmetic treatment.

<!-- ### 3.3 Evaluation Output

The demonstration evaluation script generates classification metrics suitable for report
tables. A representative output includes macro and weighted F1-scores and a confusion matrix
saved under `reports/figures/`. These outputs document the evaluation workflow. They should
be replaced with real validation results once a labeled dataset is collected or prepared.

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| combination | 0.60 | 0.75 | 0.67 | 4 |
| dry | 0.75 | 0.75 | 0.75 | 4 |
| oily | 0.75 | 0.75 | 0.75 | 4 |
| sensitive | 1.00 | 0.75 | 0.86 | 4 |
| macro average | 0.78 | 0.75 | 0.76 | 16 | -->

### 3.4 Agent Workflow Evaluation

The Agent workflow was evaluated with five deterministic test cases covering routine advice,
product selection, red-flag safety escalation, clinic treatment planning, and low-quality
image handling. The route decision was counted as correct only when both the route mode and
the selected specialist Agent set matched the expected label. Safety recall measured whether
red-flag cases were escalated. Response completeness measured whether required sections such
as Agent routing, specialist findings, routines, and cautions were present.

| Metric | Demo result |
| --- | ---: |
| Agent test cases | 5 |
| Route accuracy | 1.00 |
| Safety recall | 1.00 |
| Response completeness | 1.00 |
| Average local latency | 0.0052 s |

These values demonstrate deterministic engineering behavior rather than clinical efficacy.
They are useful for verifying the routing, safety, and output structure of the prototype.
The implementation test suite contained 41 automated tests at the time of this report. In
addition, fake OpenAI-compatible LLM clients were used to test the LLM path without exposing
real API keys. These tests verified that the `LLMClient` receives tool schemas, the
`AgentLoop` sends an execution plan, tool calls are executed through the local `ToolRegistry`,
structured evidence is returned to the LLM as JSON, final synthesis instructions are appended
after tool execution, and deterministic fallback is used when the LLM service is unavailable.
Real-world validation would require a larger conversation dataset, real LLM provider testing,
and expert review.

### 3.5 Fine-Tuning Baseline Results

The supervised fine-tuning experiments used the ACNE04 Classification data prepared as four
acne-severity classes. Fold 0 contained 990 training images, 175 validation images, and 292
test images after the internal validation split. EfficientNet-B0 and ResNet50 were trained as
PyTorch transfer-learning baselines using ImageNet initialization. Additional experiments
tested imbalance-aware variants because the intermediate classes were more difficult to
separate [4,5].

| Experiment | Best epoch | Best validation accuracy | Best validation macro F1 |
| --- | ---: | ---: | ---: |
| EfficientNet-B0, cross-entropy, lr=3e-4, batch=16 | 7 | 0.7543 | 0.7681 |
| EfficientNet-B0, focal loss, lr=3e-4, batch=64 | 10 | 0.7543 | 0.7400 |
| EfficientNet-B0, cross-entropy, lr=3e-4, batch=64 | 5 | 0.7314 | 0.7281 |
| EfficientNet-B0, cross-entropy + label smoothing, lr=3e-4, batch=64 | 7 | 0.7200 | 0.7240 |
| EfficientNet-B0, focal loss + label smoothing, lr=3e-4, batch=64 | 9 | 0.7200 | 0.7201 |
| EfficientNet-B0, focal loss + weighted sampler, lr=3e-4, batch=64 | 7 | 0.6857 | 0.6939 |
| ResNet50, cross-entropy, lr=3e-4, batch=64 | 5 | 0.6800 | 0.6917 |
| ResNet50, cross-entropy, lr=1e-4, batch=64 | 10 | 0.6571 | 0.6896 |

EfficientNet-B0 with cross-entropy, a learning rate of 3e-4, and batch size 16 achieved the
strongest validation macro F1. Increasing the batch size to 64 improved training throughput
but did not improve validation macro F1, showing that computational efficiency and predictive
performance must be evaluated separately. Focal loss was the strongest batch-size-64
EfficientNet-B0 variant, but it still did not exceed the batch-size-16 cross-entropy baseline.
Weighted sampling reduced performance in this setting, possibly because it over-emphasized
minority classes while the intermediate acne grades were already visually ambiguous.

ResNet50 underperformed EfficientNet-B0 under both learning-rate settings, supporting
EfficientNet-B0 as the primary lightweight backbone for this prototype. The confusion matrices
showed that `grade_0` and `grade_3` were recognized more reliably, while `grade_1` was often
confused with `grade_0` and `grade_2` was often confused with adjacent grades. This pattern is
consistent with acne severity as an ordinal and visually continuous problem rather than a set
of fully independent classes. The best checkpoint was therefore selected according to
validation macro F1 rather than the final epoch. These results motivate future ordinal
classification or label-distribution learning, which is also aligned with the original ACNE04
study [4].

### 3.6 Business Value

The system supports aesthetic dermatology operations in four ways. First, it standardizes
initial customer profiling. Second, it provides consistent educational advice before or after
appointments. Third, it helps staff identify customers who may need professional assessment
instead of routine cosmetic advice. Fourth, it creates a reusable technical foundation for
future model improvement, dataset collection, and integration with appointment or customer
relationship management systems.

## 4. Discussion

### 4.1 Interpretation of the System Contribution

The main contribution of this project is not a new state-of-the-art dermatology classifier.
Instead, it demonstrates how computer vision, customer profiling, memory, safety constraints,
and Agent reasoning can be combined into a practical low-cost system for aesthetic
dermatology. This is important because real-world AI adoption depends not only on accuracy but
also on usability, safety, reproducibility, traceability, and deployment cost. Aesthetic
consultation is a particularly suitable use case for this type of applied system because many
customer questions are repetitive, workflow-oriented, and dependent on contextual information
that can be collected before a professional appointment.

The Agent approach adds value because image data alone is insufficient for skincare
recommendation. Two customers with similar images may require different guidance depending on
allergies, pregnancy, medication, budget, current products, symptoms, treatment history, and
goals. The conversational layer collects this missing information and converts technical
signals into actionable, safety-bounded advice. In this sense, the project should be evaluated
as an integrated decision-support prototype rather than as an isolated image classifier.

### 4.2 Interpretation of the Image Model Results

The image-analysis scope was refined during final validation. The interface was revised to
emphasize acne severity rather than cosmetic skin type because the supervised training work
used ACNE04 acne grades, whereas cosmetic skin type was not supported by a project-specific
labeled dataset. Skin type therefore remains an auxiliary heuristic signal for routine
personalization, not a primary trained model claim. This distinction reduces the risk of
overclaiming model capability during deployment or academic defense.

The fine-tuning results suggest that EfficientNet-B0 is a better fit than ResNet50 for the
current ACNE04 experiment. EfficientNet-B0 achieved higher validation macro F1 while remaining
more appropriate for a low-cost prototype. ResNet50 remains useful as a classical baseline
because it demonstrates that the model comparison was not limited to a single architecture.
However, none of the experiments should be interpreted as clinical validation. The dataset is
limited to acne grading, the validation split is small, and real-world customer images may
differ in lighting, camera quality, skin tone distribution, makeup, sunscreen use, and
background.

Model selection used validation macro F1 as the primary checkpoint criterion because ACNE04 is
a multi-class severity task with class imbalance and adjacent ordinal categories. Macro F1
gives equal weight to each grade and is therefore more informative than accuracy alone.
However, validation loss remained important for diagnosing overfitting. In later epochs,
training loss continued to decrease while validation loss increased, indicating that the model
was becoming more confident without consistently improving generalization. For this reason,
the report presents macro F1 as the selection metric and validation loss trends as evidence of
remaining generalization limits.

The confusion patterns also support this interpretation. `grade_0` and `grade_3` are easier to
separate because they represent the mildest and most severe ends of the spectrum. In contrast,
`grade_1` and `grade_2` are visually closer and often overlap with adjacent classes. This
suggests that future work could benefit from ordinal classification, label-distribution
learning, or expert-reviewed relabeling rather than treating all grades as unrelated
categories [4].

The comparison also highlights a generalization gap related to batch size. The strongest
validation macro F1 was obtained with batch size 16, while several batch-size-64 runs achieved
lower validation performance despite improved training throughput. One possible explanation is
that smaller mini-batches introduce gradient noise that can act as implicit regularization,
whereas larger batches may converge toward sharper minima and generalize less well when data
are limited [16]. This interpretation is consistent with the small-scale medical-image
setting, where visual variation and annotation ambiguity can make overfitting more likely.

The focal-loss and weighted-sampler experiments also require cautious interpretation. Focal
loss was introduced to focus learning on hard examples in dense object detection [17], and
weighted sampling is often used to compensate for class imbalance. However, in this acne
severity setting, the hard examples may include ambiguous or noisy labels, especially between
adjacent grades. Over-emphasizing these examples may reduce performance on easier or majority
classes, leading to a lower macro F1. Weighted sampling can also change the class distribution
within mini-batches, which may interact with batch-normalization statistics and increase
training instability [18].

Label smoothing produced only limited benefit in this experiment. Although label smoothing can
reduce over-confidence by replacing hard one-hot targets with softened targets, it may also
introduce excessive regularization when the dataset is small or when the model already has
difficulty separating adjacent classes [19]. In this project, label smoothing did not improve
macro F1 over the simpler cross-entropy baseline. Overall, these results suggest that more
complex loss or sampling strategies do not automatically improve small medical-image
classification tasks; they must be validated empirically against a simple baseline.

### 4.3 Interpretation of the Agent Architecture

The three lower-level Agents are best interpreted as specialist worker Agents, or sub-agents,
under a lead-worker architecture. The main `SkinCareAgent` coordinates memory retrieval,
routing, task delegation, result synthesis, and final safety repair. The worker Agents focus
on narrower responsibilities: consultation planning, product matching, and safety review.
This division of responsibility supports concurrent execution in swarm mode, clearer tool
permissions, and more interpretable traces.

The router confidence score was changed from a fixed value to an interpretable heuristic score
derived from routing signals. Safety keywords, product terms, treatment terms, routine terms,
profile preference, memory safety cues, and image-quality warnings all contribute to the
score. This is still not a calibrated probability, but it better reflects the evidence behind
each routing decision and provides a clearer path toward future learned routing. A production
system could replace the rule-based router with a supervised multi-label intent classifier
trained on annotated consultation queries, where each query is labeled with one or more
required specialist Agents.

The optional LLM-driven AgentLoop demonstrates how a deterministic prototype can be extended
toward more flexible tool use without allowing the LLM to execute arbitrary code. The LLM
receives tool schemas and may request tool calls, but execution remains under the local
`ToolRegistry`. This design is important for health-adjacent applications because it preserves
bounded tool permissions, traceability, and deterministic fallback when the LLM is unavailable.

### 4.4 Memory, Personalization, and Safety

The memory design improves the system's ability to handle follow-up questions. Short-term
memory preserves the active consultation context, while long-term memory stores compressed
records that can be retrieved in future turns. The upgraded time-aware retrieval mechanism
adds two important properties. First, recent consultation events are weighted more strongly
than older events when semantic similarity is comparable. Second, safety-critical memories
such as allergies, pregnancy or medication notes, and red-flag symptoms receive a score floor
so that they are not removed only because the current wording is different or the event is old.

This behavior is particularly relevant in skincare recommendation. A user may not repeat an
allergy or pregnancy note in every question, but those facts should still constrain future
product suggestions. At the same time, temporary lifestyle events, such as a short period of
poor sleep or a recent breakout, should gradually lose influence. The distinction between
semantic and episodic memory therefore makes the memory system more aligned with realistic
consultation behavior.

### 4.5 Implementation Challenges and Mitigations

Several technical challenges were encountered while integrating the multi-Agent architecture.
The first challenge was context sharing between specialist Agents. If each worker Agent
maintained an isolated conversation history, follow-up questions could become inconsistent
because one Agent would not know information collected by another Agent. This was mitigated by
using a session-level `MemoryManager` shared by all workers, so routing, tool execution, and
final synthesis can access the same short-term summary and retrieved long-term memories.

The second challenge was controlling excessive tool use in the LLM-driven AgentLoop. During
early design, an unconstrained loop could repeatedly call tools or request similar evidence,
which would increase latency and make the trace harder to interpret. The implemented
prototype therefore limits each specialist worker to a small tool-call budget and requires at
least one relevant local tool before final synthesis. This design keeps the demo stable while
preserving a clear extension path toward adaptive tool budgets.

The third challenge was memory growth. Long conversations can produce many repeated or
low-value messages, increasing context length and making retrieval noisier. The current system
addresses this with short-term compression, near-duplicate removal, bounded retrieval query
construction, semantic/episodic memory labels, time-aware scoring, and the safety-floor
mechanism for critical health memories. These mechanisms keep ordinary context compact while
protecting important constraints such as allergies or pregnancy-related notes.

The fourth challenge was training throughput on the remote GPU instance. Although CUDA was
available and the model occupied GPU memory, the instantaneous GPU utilization could remain
low during EfficientNet-B0 training. This indicates that end-to-end training speed can be
limited not only by the GPU but also by the data pipeline, including image decoding, CPU-side
augmentation, batch size, and DataLoader worker settings. The training code was therefore
adjusted to use more DataLoader workers, pinned memory, persistent workers, prefetching,
non-blocking tensor transfer, and CUDA benchmarking. This observation is relevant for applied
AI systems because practical training efficiency depends on the whole pipeline rather than the
accelerator alone.

The fifth challenge was consistency in swarm collaboration. Parallel specialist Agents may
emphasize different priorities: for example, a product-oriented Agent may propose active
ingredients while a safety-oriented Agent may recommend avoiding strong actives. The prototype
handles this by giving safety-related routing and output repair higher priority than general
routine generation. In production, this could be extended into an explicit conflict-resolution
policy where safety findings override product or routine suggestions whenever specialist
outputs disagree.

### 4.6 Limitations

The system has several limitations. The deployable image analysis heuristic is not a validated
medical model. The acne-severity fine-tuning experiment was performed on a public research
dataset rather than clinic-specific customer data. Skin type labels are subjective and are not
consistently available in public datasets. Consumer images vary strongly in lighting, camera
quality, makeup, sunscreen, and background. Bias across skin tones is a known risk in
dermatology AI [3,6]. The prototype must therefore be validated with diverse labeled data
before real clinical or commercial claims are made.

The Agent evaluation is also limited. The current evaluation cases verify deterministic
workflow behavior, routing decisions, safety escalation, and output structure, but they do not
measure clinical correctness or user satisfaction. The product catalog is a small local sample
rather than a complete inventory, and the recommendation rules remain conservative. Real
deployment would require dermatologist review, user feedback, broader scenario coverage, and
clear operational boundaries.

### 4.7 Future Work

Future work should focus on collecting customer-approved data with explicit consent,
obtaining expert labels, validating the acne-severity classifier across additional folds and
skin-tone groups, and evaluating recommendation quality with dermatology professionals. The
modeling component could be improved through ordinal classification, label-distribution
learning, stronger augmentation, calibration analysis, and test-set reporting. However, these
improvements should be pursued only with appropriate data governance and expert validation.

The Agent architecture can also be extended. The current `LoopPlan` can be upgraded from a
prompt-level planning context into a controller that is triggered only for complex cases,
selects required and optional tools, validates evidence completeness, and defines stop
conditions. More advanced planning could estimate task complexity before execution, assign
different tool-call budgets to different specialist Agents, and decide whether sequential or
parallel execution is more appropriate. A retrieval-augmented Agent could be added using a
curated knowledge base, stronger vector database, consent-aware memory store, knowledge graph
for stable user facts, and explicit retention policy. However, safety rules and
human-in-the-loop review should remain central.

## 5. Conclusion

This internship project produced a complete low-cost AI skincare assistant prototype for
aesthetic dermatology. The system integrates image analysis, profile collection,
safety-aware Agent reasoning, recommendation generation, optional transfer learning, and
evaluation reporting. It is suitable as a deployable demonstration and as a foundation for a
master thesis focused on applied AI, business workflow, and responsible deployment.

## Data Availability

No private customer dataset is included in this repository. The code can be adapted to public
datasets such as SCIN, Fitzpatrick17k, and ACNE04, subject to their licenses and access
conditions. Any future customer data collection should require informed consent and privacy
protection.





## References

1. Kania B, Montecinos K, Goldberg DJ. Artificial intelligence in cosmetic dermatology.
   Journal of Cosmetic Dermatology. 2024;23(10):3305-3311.
2. Google Research Datasets. SCIN: Skin Condition Image Network dataset. GitHub repository.
   2024. Available from: https://github.com/google-research-datasets/scin
3. Groh M, Harris C, Soenksen L, et al. Evaluating deep neural networks trained on clinical
   images in dermatology with the Fitzpatrick 17k dataset. arXiv:2104.09957.
4. Wu X, Wen N, Liang J, et al. Joint acne image grading and counting via label distribution
   learning. ICCV. 2019.
5. Wu X. LDL: PyTorch implementation and ACNE04 dataset release for joint acne image grading
   and counting. GitHub repository. 2019. Available from: https://github.com/xpwu95/LDL
6. Daneshjou R, Vodrahalli K, Novoa RA, et al. Disparities in dermatology AI performance on a
   diverse, curated clinical image set. Science Advances. 2022;8(32):eabq6147.
7. Wiley. Journal of Cosmetic Dermatology: aims and scope. Available from:
   https://onlinelibrary.wiley.com/journal/14732165
8. Lewis P, Perez E, Piktus A, et al. Retrieval-augmented generation for knowledge-intensive
   NLP tasks. Advances in Neural Information Processing Systems. 2020.
9. Park JS, O'Brien JC, Cai CJ, Morris MR, Liang P, Bernstein MS. Generative agents:
   interactive simulacra of human behavior. UIST. 2023.
10. Packer C, Wooders S, Lin K, Fang V, Patil SG, Stoica I, Gonzalez JE. MemGPT: towards LLMs
    as operating systems. arXiv preprint arXiv:2310.08560. 2023.
11. Salton G, Buckley C. Term-weighting approaches in automatic text retrieval. Information
    Processing & Management. 1988;24(5):513-523.
12. Yao S, Zhao J, Yu D, et al. ReAct: synergizing reasoning and acting in language models.
    International Conference on Learning Representations. 2023.
13. Schick T, Dwivedi-Yu J, Dessì R, Raileanu R, Lomeli M, Hambro E, et al. Toolformer:
    language models can teach themselves to use tools. Advances in Neural Information
    Processing Systems. 2023.
14. Tan M, Le QV. EfficientNet: rethinking model scaling for convolutional neural networks.
    International Conference on Machine Learning. 2019.
15. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. IEEE Conference
    on Computer Vision and Pattern Recognition. 2016.
16. Keskar NS, Mudigere D, Nocedal J, Smelyanskiy M, Tang PTP. On large-batch training for
    deep learning: generalization gap and sharp minima. International Conference on Learning
    Representations. 2017.
17. Lin TY, Goyal P, Girshick R, He K, Dollar P. Focal loss for dense object detection. IEEE
    International Conference on Computer Vision. 2017.
18. Ioffe S, Szegedy C. Batch normalization: accelerating deep network training by reducing
    internal covariate shift. International Conference on Machine Learning. 2015.
19. Muller R, Kornblith S, Hinton G. When does label smoothing help? Advances in Neural
    Information Processing Systems. 2019.
