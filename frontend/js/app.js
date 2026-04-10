document.addEventListener("DOMContentLoaded", () => {
    initChart();
    initGauge();
    connectWebSocket();
    // Start gauge at neutral state
    setTimeout(() => updateGauge(50), 500);
});

let chart;
let lineSeries;

function initChart() {
    const chartContainer = document.getElementById('tvchart');
    chart = LightweightCharts.createChart(chartContainer, {
        width: chartContainer.clientWidth,
        height: chartContainer.clientHeight,
        layout: {
            background: { type: 'solid', color: 'transparent' },
            textColor: '#dfdfe6',
        },
        grid: {
            vertLines: { color: '#2b2c31' },
            horzLines: { color: '#2b2c31' },
        },
        timeScale: {
            borderColor: '#2b2c31',
            timeVisible: true,
        },
    });

    lineSeries = chart.addLineSeries({
        color: '#2962ff',
        lineWidth: 2,
    });

    window.addEventListener('resize', () => {
        chart.resize(chartContainer.clientWidth, chartContainer.clientHeight);
    });
    
    // Sample initial data
    lineSeries.setData([
        { time: '2023-01-01', value: 2400 },
        { time: '2023-01-02', value: 2450 },
        { time: '2023-01-03', value: 2420 },
        { time: '2023-01-04', value: 2500 }
    ]);
}

let gaugePath;

function initGauge() {
    const width = 200, height = 120;
    const svg = d3.select("#riskGauge")
        .append("svg")
        .attr("width", width)
        .attr("height", height);

    const arc = d3.arc()
        .innerRadius(60)
        .outerRadius(80)
        .startAngle(-Math.PI / 2)
        .cornerRadius(4);

    svg.append("path")
        .datum({ endAngle: Math.PI / 2 })
        .style("fill", "#2b2c31")
        .attr("d", arc)
        .attr("transform", `translate(${width/2}, ${height-10})`);

    gaugePath = svg.append("path")
        .datum({ endAngle: -Math.PI/2 })
        .style("fill", "#00c853")
        .attr("d", arc)
        .attr("transform", `translate(${width/2}, ${height-10})`);
}

function updateGauge(score) {
    document.getElementById("riskScoreVal").innerText = Math.round(score);
    const targetAngle = -Math.PI/2 + (Math.PI * (score / 100));
    
    let color = "#00c853";
    let level = "VERY LOW";
    let cssClass = "very-low";
    if (score >= 20) { color = "#69f0ae"; level = "LOW"; cssClass = "low"; }
    if (score >= 40) { color = "#ffd740"; level = "MODERATE"; cssClass = "moderate"; }
    if (score >= 55) { color = "#ff9100"; level = "ELEVATED"; cssClass = "elevated"; }
    if (score >= 70) { color = "#ff5252"; level = "HIGH"; cssClass = "high"; }
    if (score >= 85) { color = "#d50000"; level = "EXTREME"; cssClass = "extreme"; }

    const arc = d3.arc()
        .innerRadius(60)
        .outerRadius(80)
        .startAngle(-Math.PI / 2)
        .cornerRadius(4);

    gaugePath.transition()
        .duration(1000)
        .style("fill", color)
        .attrTween("d", function(d) {
            const i = d3.interpolate(d.endAngle, targetAngle);
            return function(t) {
                d.endAngle = i(t);
                return arc(d);
            }
        });

    const levelElement = document.getElementById("riskLevelText");
    levelElement.innerText = level;
    levelElement.className = `level-text ${cssClass}`;
    levelElement.style.color = color;
}

function connectWebSocket() {
    // If not running dynamically, wait
    if(!window.location.host) return;
    
    const wsUrl = `ws://${window.location.host}/ws`;
    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        console.log("WebSocket connected");
        addLog("SYSTEM LAUNCHED - Real-time processing active", "info");
    };

    ws.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            if (data.type === "update") {
                if (data.chartData) lineSeries.setData(data.chartData);
                if (data.riskScore !== undefined) updateGauge(data.riskScore);
                
                if (data.signal) {
                    const sb = document.getElementById("signalBadge");
                    sb.innerText = data.signal;
                    if(data.signal.includes("BUY")) sb.style.background = "#00c853";
                    else if(data.signal.includes("SELL")) sb.style.background = "#ff5252";
                    else sb.style.background = "#ffd740";
                }
                if (data.confidence !== undefined) document.getElementById("confVal").innerText = data.confidence + "%";
            } else if (data.type === "alert") {
                addLog(data.message, data.priority.toLowerCase());
            } else if (data.type === "heartbeat") {
                console.log("Heartbeat received");
            }
        } catch(e) {
            console.error(e);
        }
    };

    ws.onclose = () => {
        console.log("WebSocket disconnected");
        setTimeout(connectWebSocket, 5000);
    };
}

function addLog(msg, type="info") {
    const logContainer = document.getElementById("alertLog");
    const now = new Date();
    const timeStr = now.toTimeString().split(' ')[0];
    
    const row = document.createElement("div");
    row.className = `log-row ${type}`;
    row.innerHTML = `<span>${timeStr}</span> ${msg}`;
    
    logContainer.prepend(row);
}
