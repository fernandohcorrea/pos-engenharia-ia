import tf from '@tensorflow/tfjs-node';



async function trainModel(inputXs, outputYs) {
    const model = tf.sequential();


    // A ReLU age como um filtro:
    // É como se ela deixasse somente os dados interessantes seguirem viagem na rede
    /// Se a informação chegou nesse neuronio é positiva, passa para frente!
    // se for zero ou negativa, pode jogar fora, nao vai servir para nada
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activatAsion: 'relu' }))

    // Saída: 3 neuronios
    // um para cada categoria (premium, medium, basic)

    // activation: softmax normaliza a saida em probabilidades
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }))


    model.compile({
        optimizer: 'adam',
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    })

    // Treinamento do modelo
    // verbose: desabilita o log interno (e usa só callback)
    // epochs: quantidade de veses que vai rodar no dataset
    // shuffle: embaralha os dados, para evitar viés
    await model.fit(
        inputXs,
        outputYs,
        {
            verbose: 0,
            epochs: 100,
            shuffle: true,
            callbacks: {
                onEpochEnd: (epoch, log) => console.log(
                    `Epoch: ${epoch}: loss = ${log.loss}`
                )
            }
        }
    )

    return model
}


const dataTreinamento = [
    {
        nome: "Fernando",
        idade: 45,
        partido: "azul",
        ensino: "Superior",
    },
    {
        nome: "Ana",
        idade: 30,
        partido: "vermelho",
        ensino: "Médio",
    },
    {
        nome: "Carlos",
        idade: 25,
        partido: "amarelo",
        ensino: "Fundamental",
    },
    {
        nome: "Maria",
        idade: 35,
        partido: "amarelo",
        ensino: "Superior",
    },
    {
        nome: "João",
        idade: 40,
        partido: "azul",
        ensino: "Médio",
    },
];

const maxIdade = Math.max(...dataTreinamento.map((pessoa) => pessoa.idade));
const minIdade = Math.min(...dataTreinamento.map((pessoa) => pessoa.idade));

const tensorDataTreinamento = dataTreinamento.map((pessoa) => {
    const idadeNormalizada = (pessoa.idade - minIdade) / (maxIdade - minIdade);
    
    return [
        idadeNormalizada,
        pessoa.partido === "azul" ? 1 : 0,
        pessoa.partido === "vermelho" ? 1 : 0,
        pessoa.partido === "amarelo" ? 1 : 0,
        pessoa.ensino === "Fundamental" ? 1 : 0,
        pessoa.ensino === "Médio" ? 1 : 0,
        pessoa.ensino === "Superior" ? 1 : 0,
    ];
});


const labelsNomes = ["azul", "vermelho", "amarelo"];
const tensorLabels = [
    [1, 0, 0], // azul - Fernando
    [0, 1, 0], // vermelho - Ana
    [0, 0, 1], // amarelo - Carlos
];

const inputXs = tf.tensor2d(tensorDataTreinamento);
const outputYs = tf.tensor2d(tensorLabels);

const model = await trainModel(inputXs, outputYs);

const novaPessoa = { nome: "Lucas", idade: 32, partido: "vermelho", ensino: "Médio" };
const idadeNormalizadaNovaPessoa = (novaPessoa.idade - minIdade) / (maxIdade - minIdade);

const tensorNovaPessoa = [
    [
        idadeNormalizadaNovaPessoa,
        novaPessoa.partido === "azul" ? 1 : 0,
        novaPessoa.partido === "vermelho" ? 1 : 0,
        novaPessoa.partido === "amarelo" ? 1 : 0,
        novaPessoa.ensino === "Fundamental" ? 1 : 0,
        novaPessoa.ensino === "Médio" ? 1 : 0,
        novaPessoa.ensino === "Superior" ? 1 : 0,
    ]
];


