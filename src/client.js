const getPrediction = async (data) => {
    const url = process.env.API_URL || 'http://localhost:8080/predict';
    const response = await fetch(url, {
        method: 'POST',
        body: JSON.stringify(data)
    });
    return response.json();
};
