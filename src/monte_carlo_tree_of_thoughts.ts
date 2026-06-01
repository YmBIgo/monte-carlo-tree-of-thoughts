import OpenAI from "openai";
import fs from "fs/promises";

type Node = {
  id: string;
  stateDirection: string | null;
  prevState: string | null;
  state: string;
  parentId: string | null;
  children: Node[]; // rolloutで生成された子ノードを保持するためのプロパティ
  layerChildren: Node[]; // 最終決定された子ノードを保持するためのプロパティ
  score: number;
  depth: number;
  visit: number;
}

const GPT_MODEL = "gpt-5.5";

const ROLLOUT_PROMPT = `あなたはテクニカルライターです。
与えられた文章をもとに、その続きの文章を100〜150文字程度で書いてください。
出力は以下のJSONフォーマットでお願いします。

\`\`\`json
{
  "input_text": "ここに入力された文章が入ります",
  "reasoning": "ここに続きの文章を生成するための思考過程が入ります",
  "output_text": "ここに続きの文章が入ります",
}
\`\`\`
`;

const CHOICES = {
  "causal_reasoning": {
    "meaning": "原因・結果・因果関係を述べる",
    "examples": ["したがって", "だから"]
  },
  "conditional": {
    "meaning": "条件や仮定を述べる",
    "examples": ["もし〜なら"]
  },
  "concession_and_contrast": {
    "meaning": "反論や対比を示す",
    "examples": ["しかし", "一方で"]
  },
  "addition_and_elaboration": {
    "meaning": "補足説明や詳細化を行う",
    "examples": ["さらに", "加えて"]
  },
  "evidence_and_authority": {
    "meaning": "根拠や証拠を示す",
    "examples": ["証拠によれば"]
  },
  "exemplification": {
    "meaning": "具体例を示す",
    "examples": ["例えば"]
  },
  "clarification_and_specification": {
    "meaning": "言い換えや明確化を行う",
    "examples": ["つまり", "言い換えると"]
  },
  "emphasis_and_evaluation": {
    "meaning": "重要性や評価を強調する",
    "examples": ["重要なのは"]
  },
  "sequence_and_transition": {
    "meaning": "手順や話題の移行を示す",
    "examples": ["次に"]
  },
  "conclusion_and_summary": {
    "meaning": "結論や要約を述べる",
    "examples": ["結論として"]
  }
};

const EXEMPLIFICATION_CHOICE = {
  "exemplification": {
    "meaning": "具体例を示す",
    "examples": ["例えば"]
  },
}

const SEARCH_EXEMPLIFICATION_CHOICES_PROMPT = `あなたはテクニカルライターです。
与えられた文章とその続きで使う接続詞をもとに、その続きにふさわしい文章を3つ生成してください。

\`\`\`json
${JSON.stringify(EXEMPLIFICATION_CHOICE, null, 2)}
\`\`\`

この中から、続きの文章に最もふさわしい接続詞を1つ選んでください。
文脈に合わない場合は、選択肢の中から最も近いものを選んでください。
出力は以下のJSONフォーマットでお願いします。

\`\`\`json
[
{
  "choice": "${Object.keys(EXEMPLIFICATION_CHOICE)[0]}}",
  "reasoning": "文章を書くための思考過程が入ります",
  "output_text": "ここに接続詞を含んだ続きの文章が入ります",
},
{
  "choice": "${Object.keys(EXEMPLIFICATION_CHOICE)[0]}}",
  "reasoning": "文章を書くための思考過程が入ります",
  "output_text": "ここに接続詞を含んだ続きの文章が入ります",
},
{
  "choice": "${Object.keys(EXEMPLIFICATION_CHOICE)[0]}}",
  "reasoning": "文章を書くための思考過程が入ります",
  "output_text": "ここに接続詞を含んだ続きの文章が入ります",
}
]
\`\`\`
`;

const SEARCH_CHIOICES_PROMPT = `あなたはテクニカルライターです。
与えられた文章をもとに、その続きにふさわしい接続詞を以下から選んでください。

\`\`\`json
${JSON.stringify(CHOICES, null, 2)}
\`\`\`
この中から、続きの文章に最もふさわしい接続詞を5つまで選んでください。
文脈に合わない場合は、5つ未満の選択肢を選んでも構いません。
出力は以下のJSONフォーマットでお願いします。

\`\`\`json
[
{
  "choice": "ここに選んだ接続詞のキーが入ります（例: causal_reasoning）",
  "reasoning": "ここに選んだ理由が入ります",
  "output_text": "ここに接続詞を含んだ続きの文章が入ります",
},
{
  "choice": "ここに選んだ接続詞のキーが入ります（例: conditional）",
  "reasoning": "ここに選んだ理由が入ります",
  "output_text": "ここに接続詞を含んだ続きの文章が入ります",
},
...
]
\`\`\`
`;

const EVALUATION_PROMPT = `あなたはテクニカルライターです。
与えられた文章を評価してください。
評価は以下の観点で行ってください。

1. 文脈との関連性: 文章が前の内容とどれだけ関連しているか
2. 接続詞の適切さ: 選んだ接続詞が文脈にどれだけ合っているか
3. 文章の質: 文章の明確さ、説得力、創造性など
4. 以下の文章と比べての優劣: 文章が以下の文章と比べてどれだけ優れているか

\`\`\`txt
既存の洗濯機に代わる新しい洗濯機の案は、主に以下の方法が有効だ。まず、「洗濯する」という目的そのものを見直す方法である。現在の洗濯機は、水と洗剤を使って衣類の汚れを落とすことを前提としている。しかし、本当に必要なのは「衣類を清潔な状態に保つこと」であり、必ずしも大量の水を使う必要はない。例えば、超音波やレーザー、プラズマ、オゾンなどを利用して汚れや臭いを分解する装置が実現できれば、洗濯という工程自体を大幅に短縮できる可能性がある。次に、「汚れを落とす」から「汚れを付着させない」への発想転換である。現在でも撥水加工や防汚加工が存在するが、さらに進化した素材が開発されれば、衣類自体が汚れや臭いを自己分解するようになるかもしれない。例えば光触媒や抗菌技術を応用し、日光や室内光を浴びるだけで汚れが分解される服が一般化すれば、洗濯機の利用頻度は大きく減少する。また、「家庭ごとに洗濯する」という前提を変える方法もある。現在は各家庭が洗濯機を所有しているが、将来的には地域やマンション単位で大型の自動洗濯設備を共有するモデルも考えられる。利用者は専用ボックスに衣類を入れるだけで、自動回収・洗浄・乾燥・返却まで行われる。これはクラウドコンピューティングが企業内サーバーを置き換えたように、洗濯のインフラ化とも言える。さらに、ロボット技術との融合も有望である。現在の洗濯では、洗濯機に入れる、干す、取り込む、畳む、収納するといった多くの作業が残っている。洗濯機そのものよりも、「洗濯作業全体」を自動化するシステムのほうが利用者にとって価値が高い可能性がある。衣類管理ロボットが各衣類を認識し、自動で洗浄から収納まで行えば、利用者は洗濯という家事から完全に解放される。さらに極端な発想として、「衣類を洗う」のではなく「衣類を循環利用する」モデルも考えられる。例えば下着やTシャツなどの日常衣類をサブスクリプション化し、使用済みの衣類を回収して専門施設で洗浄・再生する。利用者は常に清潔な衣類を受け取るだけでよく、家庭内に洗濯機を置く必要がなくなる。このモデルは、特に都市部や単身世帯で成立する可能性がある。このように、洗濯機のイノベーションは単に「洗浄力を上げる」「乾燥を速くする」といった性能向上だけではない。「洗濯する目的は何か」「なぜ家庭に洗濯機が必要なのか」という前提を問い直すことで、まったく異なる解決策が見えてくる。多くの革新的な製品がそうであったように、次世代の洗濯機は現在の洗濯機を進化させたものではなく、「洗濯」という行為そのものを再定義したシステムになるかもしれない。
\`\`\`

評価は0から100の範囲で行い、理由を添えてください。
出力は以下のJSONフォーマットでお願いします。

\`\`\`json
{
  "score": 80, // 総合的なスコアが入ります
  "reasoning": "ここに評価の理由が入ります"
}
\`\`\`
`;

const ROLLOUT_DEPTH = 2;
const ROLLOUT_ITERATION = 3;
const MCT_ITERATION = 10;
const MAX_DEPTH = 10;

export class MonteCarloTreeOfThoughts {
  private client: OpenAI;
  private rolloutDepth: number = 3;
  private rolloutIteration: number = 3;
  private mctIteration: number = 20;
  private maxDepth: number = 3; // 最大探索深度
  private frontier: Node[] = []; // 探索の最前線にあるノードを保持するプロパティ
  constructor(
    rolloutDepth: number = 3,
    rolloutIteration: number = 3,
    mctIteration: number = 20,
    maxDepth: number = 3
  ) {
    // Initialize the Monte Carlo Tree of Thoughts here
    this.client = new OpenAI({
      apiKey: process.env['OPENAI_API_KEY'], // This is the default and can be omitted
    });
    this.rolloutDepth = rolloutDepth;
    this.rolloutIteration = rolloutIteration;
    this.mctIteration = mctIteration;
    this.maxDepth = maxDepth;
  }

  async rolloutGenerator(input: string) {
    try {
      const response = await this.client.responses.create({
        model: GPT_MODEL,
        input,
        instructions: ROLLOUT_PROMPT
      });
      const responseString = response.output_text.replace(/```json/g, '').replace(/```/g, '');
      const responseJson = JSON.parse(responseString);
      return responseJson;
    } catch (error) {
      console.error("Error during rollout generation:", error);
      return "";
    }
  }

  async rollout(node: Node) {
    // Implement the rollout logic here
    let currentScores = Array(this.rolloutIteration).fill(0);
    for (let j = 0; j < this.rolloutIteration; j++) {
      let currentScore = 0;
      let currentInput = this.getCurrentState(node);
      for (let i = 0; i < this.rolloutDepth; i++) {
        // Simulate a random play and evaluate the outcome
        const result = await this.rolloutGenerator(currentInput);
        console.log(`Rollout step ${i + 1} for Node ${node.state.slice(0, 20)}:`); // Log the first 30 characters of the output
        currentInput += result.output_text; // Update the input for the next iteration
        if (this.rolloutDepth - 1 !== i) {
          continue; // 評価は最後のステップでのみ行う
        }
        try {
        const scoreResponse = await this.client.responses.create({
          model: GPT_MODEL,
          input: currentInput,
          instructions: EVALUATION_PROMPT
        });
        const scoreResponseString = scoreResponse.output_text.replace(/```json/g, '').replace(/```/g, '');
        const scoreResponseJson = JSON.parse(scoreResponseString);
        console.log(`Evaluation for Rollout step ${i + 1} for Node ${node.state.slice(0, 20)}:`, scoreResponseJson.score); // Log the evaluation score
        currentScore = scoreResponseJson.score; // Update the score based on the result
        } catch (error) {
          console.error(`Error during evaluation for Rollout step ${i + 1} for Node ${node.state.slice(0, 20)}:`, error);
          currentScore = 60; // 評価に失敗した場合はスコアを60にする
        }
      }
      currentScores[j] = currentScore;
    }
    const averageScore = Math.floor(currentScores.reduce((a, b) => a + b, 0) / this.rolloutIteration * 10) / 10; // 平均スコアを計算して小数点以下2桁に丸める
    console.log(`Average score for this rollout: ${averageScore}`);
    node.score = averageScore; // Update the node's score with the average score from the rollouts
    node.visit += 1; // Increment the visit count for the node
    return averageScore;
  }

  getCurrentState(node: Node) {
    let currentNode = node;
    let stateResult = node.state;
    if (this.frontier.length !== 1) {
      let whileLoopPreventCounter = 0; // 無限ループ防止のためのカウンター
      while(currentNode.parentId !== null && whileLoopPreventCounter < 20) {
        currentNode = this.frontier.find(n => n.id === currentNode.parentId)!;
        stateResult = currentNode.state + stateResult;
        whileLoopPreventCounter++;
      }
    }
    return stateResult;
  }

  async searchChildren(node: Node) {
    // Implement the logic to search child nodes here
    const stateResult = this.getCurrentState(node);
    if (node.depth === 0) {
      console.log(`Search children for Root Node:`, stateResult); // ルートノードの状態をログに出力
      try {
        const response = await this.client.responses.create({
          model: GPT_MODEL,
          input: stateResult,
          instructions: SEARCH_EXEMPLIFICATION_CHOICES_PROMPT
        });
        const responseString = response.output_text.replace(/```json/g, '').replace(/```/g, '');
        const responseJson = JSON.parse(responseString);
        const responseNodes = responseJson.map((choice: any, index: number): Node => ({
          id: crypto.randomUUID(), // Generate a unique ID for the child node
          stateDirection: choice.choice, // Use the chosen conjunction as the state direction
          prevState: this.getCurrentState(node), // Store the current state as the previous state for the child node
          state: choice.output_text, // Append the chosen conjunction to the state
          parentId: node.id,
          children: [],
          layerChildren: [],
          score: 0,
          depth: 1,
          visit: 0,
        }));
        return responseNodes;
      } catch (error) {
        console.error("Error during search children for Root Node:", error);
        return [];
      }
    }
    try {
      const response = await this.client.responses.create({
        model: GPT_MODEL,
        input: stateResult,
        instructions: SEARCH_CHIOICES_PROMPT
      });
      const responseString = response.output_text.replace(/```json/g, '').replace(/```/g, '');
      const responseJson = JSON.parse(responseString);
      console.log(`Search children for Node ${node.state.slice(0, 20)}:`, responseJson.output_text); // Log the first 30 characters of the state
      const responseNodes = responseJson.map((choice: any, index: number): Node => ({
        id: crypto.randomUUID(), // Generate a unique ID for the child node
        stateDirection: choice.choice, // Use the chosen conjunction as the state direction
        prevState: this.getCurrentState(node), // Store the current state as the previous state for the child node
        state: choice.output_text, // Append the chosen conjunction to the state
        parentId: node.id,
        children: [],
        layerChildren: [],
        score: 0,
        depth: node.depth + 1,
        visit: 0,
      }));
      return responseNodes;
    } catch (error) {
      console.error("Error during search children:", error);
      return [];
    }
  }

  chooseBestChild(node: Node): Node[] {
    if (node.children.length === 0) return [];

    const scored = node.children.map((child) => {
      const ucbScore =
        child.visit === 0
          ? Infinity
          : child.score + Math.sqrt(Math.log(Math.max(node.visit, 1)) / child.visit);

      return { child, ucbScore };
    });

    const bestScore = Math.max(...scored.map(x => x.ucbScore));
    return scored.filter(x => x.ucbScore === bestScore).map(x => x.child);
  }

//   chooseBestChild(node: Node) {
//     // Implement the logic to choose the best child node here
//     if (node.children.length === 0) {
//       return []; // No children to choose from
//     }
//     // Choose the child with the highest score
//     const bestChild = node.children.map((child) => {
//       if (child.visit === 0) {
//         return { ...child, ucbScore: Infinity }; // 未訪問の子ノードは無限大のスコアを与える
//       }
//       const exploitation = child.score; // 平均スコアを利用する
//       const exploration = Math.sqrt(Math.log(node.visit) / child.visit); // 探索項
//       const ucbScore = exploitation + exploration; // UCBスコアを計算
//       return { ...child, ucbScore };
//     })
//     const bestChildScore = Math.max(...bestChild.map(child => child.ucbScore));
//     const bestChildren = bestChild.filter(child => child.ucbScore === bestChildScore);
//     return bestChildren;
//   }

  async forward(node: Node, frontier: Node[]) {
    // Implement the logic to move forward in the tree here
    this.frontier = frontier; // フォワードメソッド内でfrontierを更新
    for (let i = 0; i < this.mctIteration; i++) {
      console.log(`Monte Carlo iteration ${i + 1}/${this.mctIteration}`);
      this.visualizeTree(node); // ツリーの状態を可視化
      await this.monteCarloStep(node);
    }
    await fs.writeFile(`./monte_carlo_tree_${Date.now()}.json`, JSON.stringify(this.frontier, null, 2)); // ノードの状態をJSONファイルに保存
  }

  async monteCarloStep(node: Node) {
    if (node.depth >= this.maxDepth) {
      console.log(`Reached max depth at node ${node.id}. Returning score: ${node.score}`);
      return node.score; // 最大深度に達した場合は現在のノードのスコアを返す
    }
    // Implement the logic to move forward in the tree here
    let scoreAverage = 0;
    if (node.children.length === 0) {
      if (node.visit === 0) {
        const newNode = await this.rollout(node);
        return newNode;
      } else {
        const children = await this.searchChildren(node);
        node.children = children; // Add the generated child nodes to the current node
        this.frontier.push(...children); // Add the new child nodes to the frontier
        const bestChild = this.chooseBestChild(node);
        let scoreSum = 0;
        await Promise.all(
          bestChild.map(async (child) => {
            return await this.monteCarloStep(child)
            .then(score => {
              scoreSum += score ?? 0;
            })
          })
        ); // Recursively perform Monte Carlo steps on the best child nodes
        scoreAverage = Math.floor(scoreSum / bestChild.length * 10) / 10; // 平均スコアを計算して小数点以下2桁に丸める
        console.log(`Average score for best children: ${scoreAverage}`);
        console.log(`Node ${node.id} expanded with ${children.length} children. Best child ID(s): ${bestChild.map(child => child.id).join(', ')}`);
      }
    } else {
      const bestChild = this.chooseBestChild(node);
      let scoreSum = 0;
      await Promise.all(
        bestChild.map(async(child) => {
          return await this.monteCarloStep(child)
          .then(score => {
            scoreSum += score ?? 0;
          })
        }
        )
      ); // Recursively perform Monte Carlo steps on the best child nodes
      scoreAverage = Math.floor(scoreSum / bestChild.length * 10) / 10; // 平均スコアを計算して小数点以下2桁に丸める
      console.log(`Node ${node.id} already has children. Best child ID(s): ${bestChild.map(child => child.id).join(', ')}`);
    }
    node.visit += 1; // Increment the visit count for the current node
    node.score = ((node.score * (node.visit - 1)) + scoreAverage) / node.visit; // Update the node's score with the new average score
    return scoreAverage;
  }

  visualizeTree(node: Node, prefix: string = " ") {
    console.log(`${prefix}- ${node.stateDirection ?? "Root"} (Score: ${node.score}, Visits: ${node.visit})`);
    const children = this.frontier.filter(n => n.parentId === node.id);
    children.forEach(child => this.visualizeTree(child, prefix + "  "));
  }
}

async function main() {
  const mct = new MonteCarloTreeOfThoughts(ROLLOUT_DEPTH, ROLLOUT_ITERATION, MCT_ITERATION, MAX_DEPTH);
  const rootNode: Node = {
    id: crypto.randomUUID(),
    stateDirection: null,
    prevState: null,
    state: "既存の洗濯機に代わる新しい洗濯機の案は、主に以下の方法が有効だ。それがクローゼット一体型洗浄システムで、仕組みは以下のような仕組みが考えられる。",
    // スマートフォンのバッテリーの持ちを改善する方法は主に以下の方法が有効だ。
    // 既存の洗濯機に代わる新しい洗濯機の案は、主に以下の方法が有効だ。それがクローゼット一体型洗浄システムだ。
    parentId: null,
    children: [],
    layerChildren: [],
    score: 0,
    depth: 0,
    visit: 0,
  };
  const frontier = [rootNode];
  await mct.forward(rootNode, frontier);
}

main().catch(console.error);