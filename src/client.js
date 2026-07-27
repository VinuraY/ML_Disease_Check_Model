const getPrediction = async (data) => {
    const url = process.env.API_URL || 'http://localhost:8080/predict';
    try {
        const response = await fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });
        if (!response.ok) {
            console.error(`HTTP error! status: ${response.status}`);
            return { error: 'An error occurred during prediction' };
        }
        return await response.json();
    } catch (error) {
        console.error('Operation failed', error);
        return { error: 'An error occurred during prediction' };
    }
};
